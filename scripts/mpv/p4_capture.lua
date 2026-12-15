-- Step through decoded frames, capture the Vulkan result with no OSD or dithering.
local utils = require "mp.utils"
local path = assert(os.getenv("P4_CAPTURE"))
local output = assert(io.open(path .. ".raw", "wb"))
local stamps = assert(io.open(path .. ".jsonl", "w"))
local count = tonumber(os.getenv("P4_COUNT"))
local mode = os.getenv("P4_MODE") or "video"
local index, last, busy = 0, nil, false
local function capture()
    local t = mp.get_property_number("time-pos")
    if not t or t == last then return end
    last = t
    local pic = assert(mp.command_native({"screenshot-raw", mode, "rgba64"}))
    assert(pic.format=="rgba64" and pic.stride==pic.w*8 and #pic.data==pic.stride*pic.h)
    output:write(pic.data)
    index = index+1
    local passes = {}
    for _, pass in ipairs(mp.get_property_native("vo-passes").fresh) do
        table.insert(passes,pass.desc)
    end
    stamps:write(utils.format_json({frame=index,pts=t,w=pic.w,h=pic.h,passes=passes}).."\n")
    stamps:flush()
    if index==count then
        output:close()
        stamps:close()
        mp.commandv("quit")
    else
        mp.commandv("frame-step")
    end
end
mp.register_event("playback-restart",function()
    if busy then return end
    busy=true
    mp.add_periodic_timer(.01,capture)
end)
