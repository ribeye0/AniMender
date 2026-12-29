"""Check upgrade and cache verification without a GPU or a local mpv profile."""

from itertools import product
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch

from animender.sr_channels import MODELS
from scripts import build_release, build_startup, prime_shaders


class AutoTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("lua"), "Requires Lua")
    def test_only_complete_matching_sets(self):
        # Drive the actual script with model-specific digests. A correct hash
        # under a different file name must not enable Auto.
        models = list(MODELS)
        sets = [MODELS] + [
            {m: build_startup.EXPECTED[m][t] for m in models}
            for t in build_startup.TARGETS
        ]
        driver = """
package.preload["mp.utils"] = function() return {} end
local function check(valid, hashes)
    local registered, warned = {}, false
    mp = {
        find_config_file=function(path)
            local model = path:match("AniMender%-(.-)%.glsl")
            if hashes[model] ~= "" then return model end
        end,
        command_native=function(c) return {status=0, stdout=hashes[c.args[3]]} end,
        msg={info=function() end, warn=function() warned=true end},
        register_event=function() end,
        observe_property=function() end,
        add_key_binding=function(key) registered[key]=true end
    }
    dofile("examples/mpv/animender.lua")
    assert(warned == (not valid))
    if valid then
        assert(registered.F6 and registered.F8 and registered.F9)
        assert(not registered.F7)
    else
        assert(next(registered) == nil)
    end
end
"""
        for choice in product(range(3), repeat=3):
            names = ["Fast-x1" if m == "Restore-x1" and i == 0 else m for m, i in zip(models, choice)]
            hashes = [sets[i][m] for m, i in zip(models, choice)]
            valid = all(i == 0 for i in choice) or all(
                i and build_startup.TARGETS[i - 1] == build_release.TARGETS[m]
                for m, i in zip(models, choice)
            )
            for value in ([None, "", "0" * 64, hashes[1]] if valid else [None]):
                row = hashes if value is None else [value, *hashes[1:]]
                table = ",".join(f'["{m}"]="{h}"' for m, h in zip(names, row))
                driver += f"check({str(valid and value is None).lower()}, {{{table}}})\n"
        subprocess.run(["lua", "-"], input=driver, text=True, check=True)


class PrimeTests(unittest.TestCase):
    log = (
        "[v][vo/gpu-next/libplacebo]     Device Name: Example GPU\n"
        "[i][probe] AM_READY Fast-x2\n"
        "cache_save_obj: key(123), size(42), save time(0.01 ms)\n"
    )

    def test_require_device_passes_and_disk_cache(self):
        check = prime_shaders.validate
        models = ["Fast-x2"]
        self.assertEqual(check(self.log, models, "Example GPU")[1]["save"], {"123"})
        for log, gpu in [(self.log, "wrong"), (self.log.replace("AM_READY", ""), None),
                         (self.log.split("cache_save")[0], None)]:
            with self.assertRaises(ValueError):
                check(log, models, gpu)

    def test_reuse_same_device_and_cache_keys(self):
        def run(second):
            logs = [self.log, second]
            with patch.object(prime_shaders.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)), \
                    patch.object(Path, "read_text", side_effect=logs):
                return prime_shaders.prime(Path("GLSL"), ["Fast-x2"])

        warm = self.log.replace("save", "load")
        self.assertEqual(run(warm), ("Example GPU", 1, 1))
        for log in [self.log, warm.replace("123", "abc"), warm.replace("Example", "Other")]:
            with self.assertRaises(ValueError):
                run(log)
