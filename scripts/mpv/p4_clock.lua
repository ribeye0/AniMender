-- The displayed-frame and decoder drop counters are sampled at both time boundaries.
local utils = require "mp.utils"
local path = assert(os.getenv("P4_CLOCK"))
local log = assert(io.open(path, "w"))
local start = nil
mp.register_event("playback-restart", function()
    if start then return end
    start = mp.get_time()
    mp.add_periodic_timer(0.5, function()
        local passes = mp.get_property_native("vo-passes")
        local pos = mp.get_property_number("time-pos")
        if not pos or not passes or not passes.fresh or #passes.fresh==0 then return end
        local row = {
            seconds=mp.get_time()-start,
            position=pos, fps=mp.get_property_number("container-fps"),
            speed=mp.get_property_number("speed"),
            context=mp.get_property("current-gpu-context"),
            dimensions=mp.get_property_native("osd-dimensions"),
            passes=passes.fresh,
            dropped=mp.get_property_number("frame-drop-count"),
            decoder_dropped=mp.get_property_number("decoder-frame-drop-count")
        }
        log:write(utils.format_json(row).."\n")
        log:flush()
    end)
end)
