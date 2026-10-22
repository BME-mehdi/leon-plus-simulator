module Components

using ..Physics

# Julia mirror of components.py + lung.py (Python is the reference implementation).
export GasSupply, ElectronicGasMixer, Vaporizer, BreathingCircuit, PatientLung, ScavengingSystem
export LungMechanics, MuscleEffort, lung_mechanics, muscle_effort, SimulationError
export AnesthesiaMachinePlant, step!, get_states, set_valve!, set_fgf_settings!, activate_o2_flush!
export set_patient!, set_leak!, set_expiratory_obstruction!, ode_rhs, mass_balance_residual

# 6. GasSupply
mutable struct GasSupply
    SUPPLY_PRESSURE::Float64
    o2_source::GasNode
    air_source::GasNode
    n2o_source::GasNode
end

function GasSupply()
    sp = 4.0e5
    o2 = GasNode(name="O2_supply", volume=1.0, mixture=pure("O2", 1e6), is_source=true, source_pressure=sp)
    air_node = GasNode(name="Air_supply", volume=1.0, mixture=air(1e6), is_source=true, source_pressure=sp)
    n2o = GasNode(name="N2O_supply", volume=1.0, mixture=pure("N2O", 1e6), is_source=true, source_pressure=sp)
    return GasSupply(sp, o2, air_node, n2o)
end

# 7. ElectronicGasMixer
mutable struct ElectronicGasMixer
    supply::GasSupply
    _q_o2_mol_s::Float64
    _q_air_mol_s::Float64
    _q_n2o_mol_s::Float64
    _mixture::GasMixture
end

function ElectronicGasMixer(supply::GasSupply)
    mixer = ElectronicGasMixer(supply, 0.0, 0.0, 0.0, air())
    set_flows!(mixer, 0.0, 0.0, 2.0)
    return mixer
end

function set_flows!(mixer::ElectronicGasMixer, target_o2_flow_lpm::Float64, target_n2o_flow_lpm::Float64, target_air_flow_lpm::Float64)
    q_o2_lpm = max(0.0, target_o2_flow_lpm)
    q_n2o_lpm = max(0.0, target_n2o_flow_lpm)
    q_air_lpm = max(0.0, target_air_flow_lpm)

    q_total = q_o2_lpm + q_n2o_lpm + q_air_lpm
    if q_total > 1e-12
        fio2 = (q_o2_lpm + 0.21 * q_air_lpm) / q_total
        if fio2 < 0.21
            q_o2_lpm = 0.21 * q_n2o_lpm / 0.79
        end
    end

    lpm_to_mol_s(lpm) = lpm / 60000.0 * P_ATM / (R_GAS * T_ROOM)

    mixer._q_o2_mol_s = lpm_to_mol_s(q_o2_lpm)
    mixer._q_n2o_mol_s = lpm_to_mol_s(q_n2o_lpm)
    mixer._q_air_mol_s = lpm_to_mol_s(q_air_lpm)

    n_total = mixer._q_o2_mol_s + mixer._q_n2o_mol_s + mixer._q_air_mol_s
    if n_total > 1e-12
        f_o2 = (mixer._q_o2_mol_s + 0.21 * mixer._q_air_mol_s) / n_total
        f_n2 = 0.79 * mixer._q_air_mol_s / n_total
        f_n2o = mixer._q_n2o_mol_s / n_total
        mixer._mixture = GasMixture(Dict("O2"=>f_o2, "N2"=>f_n2, "N2O"=>f_n2o), 0.0)
    else
        mixer._mixture = air()
    end
end

function total_fgf_mol_s(mixer::ElectronicGasMixer)
    return mixer._q_o2_mol_s + mixer._q_n2o_mol_s + mixer._q_air_mol_s
end

# 8. Vaporizer
mutable struct Vaporizer
    temperature::Float64
    _setpoint_pct::Float64
    _split_ratio::Float64
end

function Vaporizer(; temperature::Float64=T_ROOM)
    return Vaporizer(temperature, 0.0, 0.0)
end

function p_sat(vap::Vaporizer)
    return SEVO_PSAT_REF * exp(SEVO_PSAT_A * (vap.temperature - SEVO_TREF))
end

function set_agent_concentration!(vap::Vaporizer, vol_pct::Float64, P_abs::Float64=P_ATM)
    vap._setpoint_pct = clamp(vol_pct, 0.0, 8.0)
    ps = p_sat(vap)
    if ps > 0.0
        vap._split_ratio = min(1.0, (vol_pct / 100.0) * P_abs / ps)
    else
        vap._split_ratio = 0.0
    end
end

function enrich(vap::Vaporizer, base_mixture::GasMixture, P_abs::Float64=P_ATM)
    ps = p_sat(vap)
    f_agent = clamp((ps / P_abs) * vap._split_ratio, 0.0, ps / P_abs)
    out = clone(base_mixture)
    dil = 1.0 - f_agent
    for c in COMPONENTS
        out.fractions[c] = get(out.fractions, c, 0.0) * dil
    end
    out.fractions["agent"] = get(out.fractions, "agent", 0.0) * dil + f_agent
    normalise!(out)
    return out
end

# 9. BreathingCircuit (closed circle: bellows → absorber → driver → y-piece → exp limb → bellows)
mutable struct BreathingCircuit
    scavenger_node::GasNode
    y_piece::GasNode
    bellows::GasNode
    atmosphere::GasNode
    R_insp::Float64
    exp_limb::ExpiratoryLimbBranch
    spill_valve::ReliefValve
    nprv::ReliefValve
    absorber::CO2Absorber
    leak_R::Union{Float64, Nothing}
end

function BreathingCircuit(scavenger_node::GasNode)
    yp_C = ml_to_m3(2.0) / cmh2o_to_pa(1.0)
    y_piece = GasNode(name="y_piece", volume=ml_to_m3(50.0), mixture=air(), p_ref=P_ATM,
                      compliance=yp_C, volume_rest=ml_to_m3(50.0))
    bel_C = ml_to_m3(500.0) / cmh2o_to_pa(1.0)
    bellows = GasNode(name="bellows", volume=ml_to_m3(1000.0), mixture=air(), compliance=bel_C,
                      p_ref=P_ATM, volume_rest=ml_to_m3(1000.0))
    atmosphere = GasNode(name="atmosphere", volume=1.0, mixture=air(), is_source=true, source_pressure=P_ATM)
    valve_R = cmh2o_to_pa(2.0) / lps_to_m3s(10.0)
    return BreathingCircuit(scavenger_node, y_piece, bellows, atmosphere,
                            cmh2o_to_pa(2.0) / lps_to_m3s(1.0),
                            ExpiratoryLimbBranch("exp_limb"; resistance=cmh2o_to_pa(5.0) / lps_to_m3s(1.0)),
                            ReliefValve("spill_valve", 2.0, valve_R),
                            ReliefValve("neg_pressure_relief", 1.0, valve_R),
                            CO2Absorber(), nothing)
end

function set_leak!(c::BreathingCircuit, lpm_at_20cmh2o::Float64)
    lpm_at_20cmh2o < 0 && error("leak flow must be >= 0")
    c.leak_R = lpm_at_20cmh2o > 0 ? cmh2o_to_pa(20.0) / lpm_to_m3s(lpm_at_20cmh2o) : nothing
end

function set_expiratory_obstruction!(c::BreathingCircuit, factor::Float64)
    factor < 1.0 && error("obstruction factor must be >= 1")
    c.exp_limb.obstruction = factor
end

# 10. Patient: mechanics (lung.py) + prescribed effort + alveolar gas
#   Gauge pressures, V above relaxation volume, Pmus >= 0 inspiratory:
#   dV/dt = (Paw + Pmus − Pel(V))/R,  Pel(V) = E1·V + E2·V²
struct LungMechanics
    R::Float64
    E1::Float64
    E2::Float64
end

"Build from clinical units (cmH₂O·s/L, mL/cmH₂O, cmH₂O/L²), validating ranges."
function lung_mechanics(R_cmh2o_s_l::Float64, C_ml_cmh2o::Float64, E2_cmh2o_l2::Float64=0.0)
    0.5 <= R_cmh2o_s_l <= 100.0 || error("R=$R_cmh2o_s_l outside physiological range [0.5, 100]")
    5.0 <= C_ml_cmh2o <= 200.0 || error("C=$C_ml_cmh2o outside physiological range [5, 200]")
    0.0 <= E2_cmh2o_l2 <= 100.0 || error("E2=$E2_cmh2o_l2 outside physiological range [0, 100]")
    return LungMechanics(cmh2o_to_pa(R_cmh2o_s_l) / lps_to_m3s(1.0),
                         cmh2o_to_pa(1.0) / ml_to_m3(C_ml_cmh2o),
                         cmh2o_to_pa(E2_cmh2o_l2) / 1.0e-6)
end

elastic_pressure(m::LungMechanics, V::Float64) = m.E1 * V + m.E2 * V * V
lung_flow(m::LungMechanics, Paw::Float64, Pmus::Float64, V::Float64) = (Paw + Pmus - elastic_pressure(m, V)) / m.R

struct MuscleEffort
    period::Float64
    ti::Float64
    pmax::Float64
    onset::Float64
end

function muscle_effort(rate_bpm::Float64, pmax_cmh2o::Float64, ti_s::Union{Float64, Nothing}=nothing,
                       onset_s::Float64=0.0)
    1.0 <= rate_bpm <= 60.0 || error("rate_bpm=$rate_bpm outside [1, 60]")
    0.0 <= pmax_cmh2o <= 30.0 || error("pmax_cmh2o=$pmax_cmh2o outside [0, 30]")
    period = 60.0 / rate_bpm
    ti = ti_s === nothing ? 0.33 * period : ti_s
    0.0 < ti < period || error("ti_s=$ti must lie in (0, $period)")
    return MuscleEffort(period, ti, cmh2o_to_pa(pmax_cmh2o), onset_s)
end

function effort_pressure(e::MuscleEffort, t::Float64)
    t < e.onset && return 0.0
    tc = mod(t - e.onset, e.period)
    return tc < e.ti ? e.pmax * sin(pi * tc / e.ti)^2 : 0.0
end

effort_active(e::MuscleEffort, t::Float64) = t >= e.onset && mod(t - e.onset, e.period) < e.ti

mutable struct PatientLung
    mechanics::LungMechanics
    effort::Union{MuscleEffort, Nothing}
    frc::Float64
    lung_volume::Float64
    alveoli::GasNode
end

function PatientLung(; compliance_ml_cmh2o::Float64=50.0, resistance_cmh2o_s_l::Float64=5.0,
                     frc_ml::Float64=2500.0, E2_cmh2o_l2::Float64=0.0)
    frc = ml_to_m3(frc_ml)
    alveoli = GasNode(name="patient_lung_alveoli", volume=frc,
                      mixture=GasMixture(Dict("O2" => 0.14, "CO2" => 0.056, "N2" => 0.804)),
                      p_ref=P_ATM, temperature=T_BODY)
    return PatientLung(lung_mechanics(resistance_cmh2o_s_l, compliance_ml_cmh2o, E2_cmh2o_l2),
                       nothing, frc, 0.0, alveoli)
end

p_muscle(l::PatientLung, t::Float64) = l.effort === nothing ? 0.0 : effort_pressure(l.effort, t)

# 11. ScavengingSystem
mutable struct ScavengingSystem
    exhaust_node::GasNode
end
ScavengingSystem() = ScavengingSystem(GasNode(name="scavenger", volume=100.0, mixture=air(),
                                              is_source=true, source_pressure=P_ATM - 50.0))

# 12. State vector (1-based; same layout as components.py)
const SPECIES = COMPONENTS
const NS = length(SPECIES)
const I_YP = 1:NS
const I_BEL = NS+1:2NS
const I_V = 2NS + 1
const I_ALV = 2NS+2:3NS+1
const I_U = 3NS + 2
const I_ABS = I_U + 1
const I_IN = I_U + 2
const I_OUT = I_U + 3
const I_LUNG = I_U + 4
const STATE_SIZE = I_U + 4
const IDX_O2 = 1
const IDX_CO2 = 4
const E_O2 = [i == IDX_O2 ? 1.0 : 0.0 for i in 1:NS]
const E_CO2 = [i == IDX_CO2 ? 1.0 : 0.0 for i in 1:NS]

fraction_vector(m::GasMixture) = [get(m.fractions, c, 0.0) for c in SPECIES]
const AIR_F = fraction_vector(air())

struct SimulationError <: Exception
    msg::String
end
Base.showerror(io::IO, e::SimulationError) = print(io, "SimulationError: ", e.msg)

# 13. AnesthesiaMachinePlant
mutable struct AnesthesiaMachinePlant
    scavenger::ScavengingSystem
    supply::GasSupply
    mixer::ElectronicGasMixer
    vaporizer::Vaporizer
    circuit::BreathingCircuit
    patient::PatientLung
    o2_flush_active::Bool
    o2_flush_mol_s::Float64
    t::Float64
    valve_tau_s::Float64
    u_cmd::Float64
    drive_mode::Symbol
    p_cmd::Float64
    q_cmd::Float64
    insp_active::Bool
    fgf_mixture::GasMixture
    state::Vector{Float64}
    inv0::Float64
end

function _update_fgf_mixture!(plant::AnesthesiaMachinePlant)
    plant.fgf_mixture = enrich(plant.vaporizer, plant.mixer._mixture, P_ATM + cmh2o_to_pa(5.0))
end

function set_fgf_settings!(plant::AnesthesiaMachinePlant; fgf_lpm::Float64=2.0, fio2_target::Float64=0.40)
    fio2_target = clamp(fio2_target, 0.21, 1.0)
    q_o2_lpm = max(0.0, (fio2_target - 0.21) / 0.79 * fgf_lpm)
    q_air_lpm = max(0.0, fgf_lpm - q_o2_lpm)
    set_flows!(plant.mixer, q_o2_lpm, 0.0, q_air_lpm)
    _update_fgf_mixture!(plant)
end

_invariant(s::Vector{Float64}) = sum(s[I_YP]) + sum(s[I_BEL]) + s[I_ABS] + s[I_LUNG] - s[I_IN] + s[I_OUT]

function AnesthesiaMachinePlant(; valve_tau_s::Float64=0.02)
    scavenger = ScavengingSystem()
    supply = GasSupply()
    circuit = BreathingCircuit(scavenger.exhaust_node)
    plant = AnesthesiaMachinePlant(scavenger, supply, ElectronicGasMixer(supply), Vaporizer(), circuit,
                                   PatientLung(), false, 0.0, 0.0, valve_tau_s, 0.0, :pressure, P_ATM, 0.0,
                                   false, air(), zeros(STATE_SIZE), 0.0)
    set_fgf_settings!(plant; fgf_lpm=2.0, fio2_target=0.40)
    set_agent_concentration!(plant.vaporizer, 0.0)
    _update_fgf_mixture!(plant)
    s = zeros(STATE_SIZE)
    s[I_YP] = circuit.y_piece.mixture.total_moles .* fraction_vector(circuit.y_piece.mixture)
    s[I_BEL] = circuit.bellows.mixture.total_moles .* fraction_vector(circuit.bellows.mixture)
    s[I_V] = plant.patient.lung_volume
    s[I_ALV] = fraction_vector(plant.patient.alveoli.mixture)
    plant.state = s
    plant.inv0 = _invariant(s)
    _sync_objects!(plant)
    return plant
end

function set_patient!(plant::AnesthesiaMachinePlant; R::Float64=5.0, C::Float64=50.0, E2::Float64=0.0,
                      effort_cmh2o::Float64=0.0, effort_rate_bpm::Float64=12.0,
                      ti_s::Union{Float64, Nothing}=nothing, onset_s::Float64=0.0)
    plant.patient.mechanics = lung_mechanics(R, C, E2)
    plant.patient.effort = effort_cmh2o > 0 ? muscle_effort(effort_rate_bpm, effort_cmh2o, ti_s, onset_s) : nothing
end

function _command_valve!(plant::AnesthesiaMachinePlant, u::Float64)
    plant.u_cmd = u
    plant.insp_active = u > 0.5
    plant.valve_tau_s <= 0.0 && (plant.state[I_U] = u)
end

function set_valve!(plant::AnesthesiaMachinePlant, name::String, value::Float64)
    if name == "insp_valve_open"
        _command_valve!(plant, value > 0.5 ? 1.0 : 0.0)
    elseif name == "exp_valve_open"
        plant.circuit.exp_limb.is_open = value > 0.5
    elseif name == "insp_pressure_target_cmh2o"
        plant.drive_mode = :pressure
        plant.p_cmd = P_ATM + cmh2o_to_pa(value)
    elseif name == "insp_flow_target_lpm"
        plant.drive_mode = :flow
        plant.q_cmd = lpm_to_m3s(max(0.0, value))
    elseif name == "insp_passive"
        value > 0.5 && (plant.drive_mode = :passive)
    elseif name == "peep_target_cmh2o"
        plant.circuit.exp_limb.peep_cmh2o = value
    elseif name == "apl_cmh2o"
        plant.circuit.spill_valve.crack_cmh2o = value
    else
        error("unknown actuator '$name'")
    end
end

function activate_o2_flush!(plant::AnesthesiaMachinePlant, active::Bool)
    plant.o2_flush_active = active
    plant.o2_flush_mol_s = active ? lpm_to_m3s(50.0) * P_ATM / (R_GAS * T_ROOM) : 0.0
end

"ODE right-hand side: pure function of t and the state vector (mirrors components.py)."
function ode_rhs(plant::AnesthesiaMachinePlant, t::Float64, s::Vector{Float64})
    c, lung = plant.circuit, plant.patient
    mech = lung.mechanics
    n_yp, n_bel = s[I_YP], s[I_BEL]
    N_yp, N_bel = sum(n_yp), sum(n_bel)
    F_yp, F_bel = n_yp ./ N_yp, n_bel ./ N_bel
    P_yp = pressure_at(c.y_piece, N_yp)
    P_bel = pressure_at(c.bellows, N_bel)
    k_yp = P_yp / (R_GAS * c.y_piece.temperature)
    V, F_alv = s[I_V], s[I_ALV]
    u = plant.valve_tau_s > 0.0 ? s[I_U] : plant.u_cmd

    # Patient: ONE airway-flow evaluation feeds both dV/dt and the y-piece balance
    Pmus = p_muscle(lung, t)
    Q_lung = lung_flow(mech, P_yp - P_ATM, Pmus, V)
    n_lung = k_yp * Q_lung

    # Driver: bellows → absorber → inspiratory valve → y-piece
    Q_drv = plant.drive_mode == :flow ? u * plant.q_cmd :
            plant.drive_mode == :passive ? u * max(0.0, P_bel - P_yp) / c.R_insp :   # driver off, check valve
            u * max(0.0, plant.p_cmd - P_yp) / c.R_insp
    drv_out = (k_yp * Q_drv) .* F_bel
    co2_removed = drv_out[IDX_CO2] * removal_fraction(c.absorber, s[I_ABS])
    drv_in = drv_out .- co2_removed .* E_CO2

    n_exp = k_yp * q(c.exp_limb, P_yp, P_bel)
    n_sp = q(c.spill_valve, P_bel, pressure(c.scavenger_node)) * P_bel / (R_GAS * c.bellows.temperature)
    n_np = q(c.nprv, P_ATM, P_bel) * P_ATM / (R_GAS * T_ROOM)
    n_lk = c.leak_R === nothing ? 0.0 : k_yp * (P_yp - P_ATM) / c.leak_R

    n_fgf = total_fgf_mol_s(plant.mixer)
    F_fgf = fraction_vector(plant.fgf_mixture)
    n_fl = plant.o2_flush_active ? plant.o2_flush_mol_s : 0.0

    ds = zeros(STATE_SIZE)
    ds[I_YP] = n_fgf .* F_fgf .+ n_fl .* E_O2 .+ drv_in .- n_exp .* F_yp .-
               n_lung .* (n_lung > 0.0 ? F_yp : F_alv) .-
               n_lk .* (n_lk > 0.0 ? F_yp : AIR_F)
    ds[I_BEL] = n_exp .* F_yp .- drv_out .- n_sp .* F_bel .+ n_np .* AIR_F
    ds[I_V] = Q_lung

    N_alv = (P_ATM + elastic_pressure(mech, V) - Pmus) * (lung.frc + V) / (R_GAS * T_BODY)
    vo2 = VO2_CONS_MOL_S * (1.0 - exp(-F_alv[IDX_O2] / 0.01))   # availability-limited uptake
    ds[I_ALV] = (max(n_lung, 0.0) .* (F_yp .- F_alv) .+ VCO2_PROD_MOL_S .* (E_CO2 .- F_alv) .-
                 vo2 .* (E_O2 .- F_alv)) ./ N_alv

    ds[I_U] = plant.valve_tau_s > 0.0 ? (plant.u_cmd - u) / plant.valve_tau_s : 0.0
    ds[I_ABS] = co2_removed
    ds[I_IN] = n_fgf + n_fl + n_np + max(-n_lk, 0.0)
    ds[I_OUT] = n_sp + max(n_lk, 0.0)
    ds[I_LUNG] = n_lung
    return ds
end

function _check_physical(plant::AnesthesiaMachinePlant, s::Vector{Float64}, dt::Float64)
    hint = " at t=$(round(plant.t, digits=4))s (dt=$dt); reduce the time step or check parameters."
    all(isfinite, s) || throw(SimulationError("non-finite state" * hint))
    for (name, r) in (("y_piece", I_YP), ("bellows", I_BEL))
        N = sum(s[r])
        (N > 0.0 && minimum(s[r]) >= -1e-9 * N) || throw(SimulationError("negative gas content in $name" * hint))
    end
    F = s[I_ALV]
    (minimum(F) >= -1e-9 && maximum(F) <= 1.0 + 1e-9) || throw(SimulationError("alveolar fraction outside [0, 1]" * hint))
    plant.patient.frc + s[I_V] > 0.0 || throw(SimulationError("lung volume below zero absolute volume" * hint))
    -1e-9 <= s[I_U] <= 1.0 + 1e-9 || throw(SimulationError("valve opening outside [0, 1]" * hint))
end

function _sync_objects!(plant::AnesthesiaMachinePlant)
    s = plant.state
    for (r, node) in ((I_YP, plant.circuit.y_piece), (I_BEL, plant.circuit.bellows))
        N = sum(s[r])
        node.mixture.total_moles = N
        for (i, c) in enumerate(SPECIES)
            node.mixture.fractions[c] = s[r][i] / N
        end
        set_volume_from_pressure!(node, pressure(node))
    end
    lung = plant.patient
    lung.lung_volume = s[I_V]
    for (i, c) in enumerate(SPECIES)
        lung.alveoli.mixture.fractions[c] = s[I_ALV][i]
    end
    lung.alveoli.volume = lung.frc + lung.lung_volume
    plant.circuit.absorber.absorbed_moles = s[I_ABS]
end

"Advance the coupled system by dt (method :rk4 or :euler); throws SimulationError, never clips."
function step!(plant::AnesthesiaMachinePlant, dt::Float64; method::Symbol=:rk4)
    _update_fgf_mixture!(plant)
    f = (t, y) -> ode_rhs(plant, t, y)
    s1 = method == :euler ? plant.state .+ dt .* f(plant.t, plant.state) : rk4_step(f, plant.t, plant.state, dt)
    _check_physical(plant, s1, dt)
    plant.state = s1
    plant.t += dt
    _sync_objects!(plant)
end

mass_balance_residual(plant::AnesthesiaMachinePlant) = _invariant(plant.state) - plant.inv0

function get_states(plant::AnesthesiaMachinePlant)
    s = plant.state
    lung, mech = plant.patient, plant.patient.mechanics
    P_yp = pressure_at(plant.circuit.y_piece, sum(s[I_YP]))
    P_bel = pressure_at(plant.circuit.bellows, sum(s[I_BEL]))
    Pmus = p_muscle(lung, plant.t)
    V = s[I_V]
    F_yp = s[I_YP] ./ sum(s[I_YP])
    F_alv = s[I_ALV]
    P_alv = elastic_pressure(mech, V) - Pmus
    return Dict{String, Float64}(
        "time_s" => plant.t,
        "Paw_cmh2o" => pa_to_cmh2o(P_yp - P_ATM),
        "Paw_pa" => P_yp - P_ATM,
        "flow_lpm" => m3s_to_lpm(lung_flow(mech, P_yp - P_ATM, Pmus, V)),
        "lung_vol_ml" => m3_to_ml(V),
        "Palv_cmh2o" => pa_to_cmh2o(P_alv),
        "Pmus_cmh2o" => pa_to_cmh2o(Pmus),
        "effort_active" => (lung.effort !== nothing && effort_active(lung.effort, plant.t)) ? 1.0 : 0.0,
        "co2_pct" => F_alv[IDX_CO2] * 100.0,
        "etco2_mmhg" => F_alv[IDX_CO2] * (P_ATM + P_alv) * 7.50062e-3,
        "agent_pct" => F_alv[5] * 100.0,
        "n2o_pct" => F_alv[3] * 100.0,
        "fao2" => F_alv[IDX_O2],
        "fio2_inspired" => F_yp[IDX_O2],
        "fio2" => plant.mixer._mixture.fractions["O2"],
        "mixer_fio2" => plant.mixer._mixture.fractions["O2"],
        "bellows_vol_ml" => m3_to_ml(plant.circuit.bellows.volume),
        "Pbellows_cmh2o" => pa_to_cmh2o(P_bel - P_ATM),
        "co2_absorber_efficiency" => removal_fraction(plant.circuit.absorber, s[I_ABS]),
        "vaporizer_setpoint_pct" => plant.vaporizer._setpoint_pct,
        "insp_active" => plant.insp_active ? 1.0 : 0.0,
        "drive_opening" => s[I_U],
        "mass_balance_residual" => mass_balance_residual(plant),
    )
end

end # module
