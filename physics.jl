module Physics

# Julia mirror of physics.py + constants.py + utils.py (Python is the reference
# implementation; constants MUST stay identical to constants.py for parity).

export COMPONENTS, GasMixture, GasNode, ExpiratoryLimbBranch, ReliefValve, CO2Absorber
export normalise!, get_partial_pressure, clone, pure, air, pressure, pressure_at
export set_volume_from_pressure!, q, removal_fraction, rk4_step
export cmh2o_to_pa, pa_to_cmh2o, lpm_to_m3s, lps_to_m3s, m3_to_ml, ml_to_m3, m3s_to_lpm
export R_GAS, P_ATM, T_ROOM, T_BODY, VCO2_PROD_MOL_S, VO2_CONS_MOL_S
export SEVO_PSAT_REF, SEVO_PSAT_A, SEVO_TREF, CO2_CAPACITY_MOLES

# Constants (identical to constants.py)
const R_GAS = 8.314
const P_ATM = 101_325.0
const T_BODY = 310.0
const T_ROOM = 293.0
const SEVO_PSAT_REF = 26_700.0
const SEVO_PSAT_A = 0.045
const SEVO_TREF = 293.0
const STP_MOLAR_VOL = 0.022_414
const CO2_CAPACITY_MOLES = (1.0 * 0.150) / STP_MOLAR_VOL
const VCO2_PROD_MOL_S = (200e-3 / 60.0 * 1e-3) * P_ATM / (R_GAS * 273.15)
const VO2_CONS_MOL_S = (250e-3 / 60.0 * 1e-3) * P_ATM / (R_GAS * 273.15)

# Clinical unit conversions (utils.py)
cmh2o_to_pa(x) = x * 98.0665
pa_to_cmh2o(x) = x / 98.0665
lpm_to_m3s(x) = x / 60_000.0
m3s_to_lpm(x) = x * 60_000.0
lps_to_m3s(x) = x * 1.0e-3
m3_to_ml(x) = x / 1.0e-6
ml_to_m3(x) = x * 1.0e-6

const COMPONENTS = ("O2", "N2", "N2O", "CO2", "agent", "He")

# Integrator shared with the plant (classical RK4)
function rk4_step(f, t::Float64, y::Vector{Float64}, dt::Float64)
    k1 = f(t, y)
    k2 = f(t + dt / 2, y .+ (dt / 2) .* k1)
    k3 = f(t + dt / 2, y .+ (dt / 2) .* k2)
    k4 = f(t + dt, y .+ dt .* k3)
    return y .+ (dt / 6.0) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end

# ---------------------------------------------------------------------------
# GasMixture
# ---------------------------------------------------------------------------
mutable struct GasMixture
    fractions::Dict{String, Float64}
    total_moles::Float64
end

function GasMixture(fractions::Union{Nothing, Dict{String, Float64}}=nothing, total_moles::Float64=0.0)
    f = Dict{String, Float64}(c => 0.0 for c in COMPONENTS)
    if fractions !== nothing
        for (k, v) in fractions
            haskey(f, k) && (f[k] = Float64(v))
        end
        s = sum(values(f))
        if abs(s - 1.0) > 1e-9
            f["N2"] = max(0.0, f["N2"] + (1.0 - s))
        end
    else
        f["O2"] = 0.21
        f["N2"] = 0.79
    end
    return GasMixture(f, total_moles)
end

function normalise!(mix::GasMixture)
    s = sum(values(mix.fractions))
    for k in keys(mix.fractions)
        mix.fractions[k] /= s
    end
end

get_partial_pressure(mix::GasMixture, component::String, total_pressure::Float64) =
    get(mix.fractions, component, 0.0) * total_pressure

clone(mix::GasMixture) = GasMixture(copy(mix.fractions), mix.total_moles)

function pure(component::String, total_moles::Float64=1.0)
    f = Dict{String, Float64}(c => 0.0 for c in COMPONENTS)
    f[component] = 1.0
    return GasMixture(f, total_moles)
end

air(total_moles::Float64=1.0) = GasMixture(Dict("O2" => 0.21, "N2" => 0.79), total_moles)

# ---------------------------------------------------------------------------
# GasNode: rigid (P = nRT/V), compliant (V = Vr + C(P − Pref)) or fixed-pressure source
# ---------------------------------------------------------------------------
mutable struct GasNode
    name::String
    volume::Float64
    mixture::GasMixture
    compliance::Union{Float64, Nothing}
    temperature::Float64
    p_ref::Float64
    is_source::Bool
    source_pressure::Float64
    volume_rest::Float64
end

function GasNode(; name::String, volume::Float64, mixture::Union{GasMixture, Nothing}=nothing,
                 compliance::Union{Float64, Nothing}=nothing, temperature::Float64=T_ROOM,
                 p_ref::Float64=P_ATM, is_source::Bool=false, source_pressure::Float64=P_ATM,
                 volume_rest::Union{Float64, Nothing}=nothing)
    mix = mixture !== nothing ? mixture : air()
    vr = volume_rest !== nothing ? volume_rest : volume
    node = GasNode(name, volume, mix, compliance, temperature, p_ref, is_source, source_pressure, vr)
    if !is_source
        node.mixture.total_moles = (p_ref * node.volume) / (R_GAS * node.temperature)
    end
    return node
end

"Absolute pressure (Pa) the node would have holding n moles."
function pressure_at(node::GasNode, n::Float64)
    node.is_source && return node.source_pressure
    T = node.temperature
    if node.compliance === nothing
        return n * R_GAS * T / max(node.volume, 1e-12)
    end
    a = node.compliance
    b = node.volume_rest - a * node.p_ref
    c = -n * R_GAS * T
    return (-b + sqrt(b * b - 4.0 * a * c)) / (2.0 * a)
end

pressure(node::GasNode) = pressure_at(node, node.mixture.total_moles)

function set_volume_from_pressure!(node::GasNode, P::Float64)
    node.volume = max(0.0, node.volume_rest + node.compliance * (P - node.p_ref))
end

# ---------------------------------------------------------------------------
# Expiratory limb: check valve + PEEP valve (referenced to atmosphere) + R
# ---------------------------------------------------------------------------
mutable struct ExpiratoryLimbBranch
    name::String
    resistance::Float64
    peep_cmh2o::Float64
    is_open::Bool
    obstruction::Float64
end

ExpiratoryLimbBranch(name::String; resistance::Float64=5.0 * 98.0665 / 1.0e-3, peep_cmh2o::Float64=0.0) =
    ExpiratoryLimbBranch(name, resistance, peep_cmh2o, true, 1.0)

function q(b::ExpiratoryLimbBranch, P_from::Float64, P_to::Float64)
    b.is_open || return 0.0
    threshold = max(P_to, P_ATM + cmh2o_to_pa(b.peep_cmh2o))
    return max(0.0, P_from - threshold) / (b.resistance * b.obstruction)
end

# ---------------------------------------------------------------------------
# Spring-loaded one-way relief valve: Q = max(0, P_from − P_to − P_crack) / R
# ---------------------------------------------------------------------------
mutable struct ReliefValve
    name::String
    crack_cmh2o::Float64
    resistance::Float64
end

q(v::ReliefValve, P_from::Float64, P_to::Float64) =
    max(0.0, P_from - P_to - cmh2o_to_pa(v.crack_cmh2o)) / v.resistance

# ---------------------------------------------------------------------------
# CO₂ absorber: removes η·(1 − absorbed/capacity) of the CO₂ flowing through it
# ---------------------------------------------------------------------------
mutable struct CO2Absorber
    capacity_mol::Float64
    eta_fresh::Float64
    absorbed_moles::Float64
end

CO2Absorber() = CO2Absorber(CO2_CAPACITY_MOLES, 0.99, 0.0)

removal_fraction(a::CO2Absorber, absorbed::Float64) =
    a.eta_fresh * max(0.0, 1.0 - absorbed / a.capacity_mol)
removal_fraction(a::CO2Absorber) = removal_fraction(a, a.absorbed_moles)

end # module
