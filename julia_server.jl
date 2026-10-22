include("physics.jl")
include("components.jl")

using ZMQ
using JSON
using .Components

function serve()
    context = Context()
    socket = Socket(context, REP)
    ZMQ.bind(socket, "tcp://*:5555")

    println("Julia Anesthesia Plant Server listening on tcp://*:5555")

    plant = AnesthesiaMachinePlant()

    while true
        msg = String(ZMQ.recv(socket))
        req = JSON.parse(msg)
        cmd = req["command"]

        resp = Dict{String, Any}("status" => "ok")

        try
            if cmd == "STEP"
                dt = Float64(req["dt"])
                step!(plant, dt; method=Symbol(get(req, "method", "rk4")))
                resp["states"] = get_states(plant)

            elseif cmd == "SET_PATIENT"
                ti = get(req, "ti_s", nothing)
                set_patient!(plant; R=Float64(req["R"]), C=Float64(req["C"]), E2=Float64(get(req, "E2", 0.0)),
                             effort_cmh2o=Float64(get(req, "effort_cmh2o", 0.0)),
                             effort_rate_bpm=Float64(get(req, "effort_rate_bpm", 12.0)),
                             ti_s=ti === nothing ? nothing : Float64(ti),
                             onset_s=Float64(get(req, "onset_s", plant.t)))

            elseif cmd == "SET_LEAK"
                set_leak!(plant.circuit, Float64(req["lpm_at_20cmh2o"]))

            elseif cmd == "RESET"
                plant = AnesthesiaMachinePlant()
                resp["states"] = get_states(plant)

            elseif cmd == "SET_VALVE"
                name = req["name"]
                value = Float64(req["value"])
                set_valve!(plant, name, value)

            elseif cmd == "SET_FGF_SETTINGS"
                fgf = Float64(req["fgf_lpm"])
                fio2 = Float64(req["fio2_target"])
                set_fgf_settings!(plant, fgf_lpm=fgf, fio2_target=fio2)

            elseif cmd == "ACTIVATE_O2_FLUSH"
                active = Bool(req["active"])
                activate_o2_flush!(plant, active)

            elseif cmd == "GET_STATES"
                resp["states"] = get_states(plant)

            else
                resp["status"] = "error"
                resp["error"] = "Unknown command: $cmd"
            end
        catch e
            resp["status"] = "error"
            resp["error"] = sprint(showerror, e, catch_backtrace())
        end

        ZMQ.send(socket, JSON.json(resp))
    end
end

serve()
