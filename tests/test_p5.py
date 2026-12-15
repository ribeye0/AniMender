import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from animender.experiments import p5_lock, p5_native, p5_scenes, p5_score


def fake_rows():
    return [
        dict(id=f"{t}_{i}", series_id=t, split="test", lq_paths=["lq"])
        for t, n in zip(p5_lock.TITLES, (12, 13))
        for i in range(n)
    ]


class HeldOutTests(unittest.TestCase):
    def test_locked_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "record"
            p5_lock.once(target, {"a": 42})
            p5_lock.once(target, {"a": 42})
            with self.assertRaises(ValueError):
                p5_lock.once(target, {"a": 43})

    def test_time_region_and_title_coverage(self):
        test = {r["id"]: r for r in fake_rows()}
        items = [
            dict(
                id=f"{t}_0",
                category=k,
                region=[0, 0, 120],
                part=0,
                start_us=11_000_000 * i,
                duration_s=10,
                description=k,
            )
            for t in p5_lock.TITLES
            for i, k in enumerate(p5_lock.CATEGORIES)
        ]
        p5_scenes.validate(items, test)
        for change in [
            dict(region=[1, 0, 120]),
            dict(region=[0, 826, 120]),
            dict(region=[0, 0, 240]),
            dict(start_us=0),
            dict(category="detail"),
            dict(id=items[7]["id"]),
        ]:
            with self.assertRaises(ValueError):
                p5_scenes.validate(items[:1] + [items[1] | change] + items[2:], test)

    def test_wrong_weights_or_splits(self):
        test = fake_rows()
        row = dict(n=64, psnr=41.0, lq_psnr=40.0, gain_db=1.0)
        result = dict(
            checkpoint="sha",
            split="test",
            dataset="key",
            episodes={r["id"]: row for r in test},
            series={k: row | dict(n=n * 64) for k, n in zip(p5_lock.TITLES, (12, 13))},
            overall=row | dict(n=1600),
            macro_psnr=41.0,
            by_cut={"0": {"n": 1600}},
        )

        def check(r):
            p5_score.check_report(r, {"dataset": "key"}, {"checkpoints": ["sha"]}, test)

        check(result)
        for change in [
            dict(checkpoint="other"),
            dict(dataset="other"),
            dict(split="val"),
            dict(episodes={}),
            dict(macro_psnr=40.0),
            dict(overall=row | dict(n=1600, gain_db=0.0)),
        ]:
            with self.assertRaises(ValueError):
                check(result | change)

    def test_no_second_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "started.json").touch()
            with (
                patch.object(p5_score, "SCORE", Path(tmp)),
                patch.object(p5_score, "evidence", return_value={}),
                patch.object(
                    p5_score.d, "read", return_value=dict(evidence={}, ok=True, notes="ok")
                ),
                patch.object(p5_score.subprocess, "run") as execute,
            ):
                with self.assertRaises(ValueError):
                    p5_score.run()
                execute.assert_not_called()

    def test_native_mse(self):
        test = fake_rows()
        rec = [
            dict(id=f"{t}_{i}", frames=240, raw_mse=0.001, output_mse=0.0001)
            for t in p5_lock.TITLES
            for i in range(6)
        ]
        with patch.object(p5_native, "rows", return_value=test):
            stats = p5_native.title_scores(rec)
            for v in stats.values():
                self.assertAlmostEqual(v["output"] - v["raw"], 10.0)
            with self.assertRaises(ValueError):
                p5_native.title_scores(rec[1:])


class ReleaseTests(unittest.TestCase):
    def test_hold_cannot_be_packaged(self):
        from animender.experiments.p5_package import assemble

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                assemble(Path(tmp), {"status": "hold", "gates": {"native": False}})
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_both_titles_and_each_playback_round_required(self):
        from animender.experiments.p5_accept import gates

        score = {"series": {k: dict(gain_db=0.2) for k in p5_lock.TITLES}}
        native = {"titles": {k: dict(raw=40.0, output=41.0) for k in p5_lock.TITLES}, "ok": True}
        clock = dict(
            pilot=False,
            rows=[
                dict(
                    mode=m,
                    shader="fast",
                    round=i,
                    dropped=0,
                    decoder_dropped=0,
                    warmup=30.0,
                    elapsed=300.0,
                    p95_ms=18.0,
                )
                for m in ("native24", "native30")
                for i in range(1, 4)
            ],
        )

        def check():
            return gates(score, native, dict(ok=True), clock)

        self.assertTrue(all(check().values()))
        clock["rows"][-1]["p95_ms"] = 26.7
        self.assertFalse(check()["playback"])
        clock["rows"][-1].update(p95_ms=19.0, decoder_dropped=1)
        self.assertFalse(check()["playback"])
        score["series"]["engage_kiss"]["gain_db"] = 0.0
        self.assertFalse(check()["patches"])
        native["titles"]["majo_no_tabitabi"]["output"] = 39.0
        self.assertFalse(check()["native"])
        clock["rows"].pop()
        with self.assertRaises(ValueError):
            check()

    def test_uncropped_subtitle_region(self):
        from animender.experiments.p5_accept import numerical

        err = dict(n=1920 * 1080 * 3 * 240, mae=0.001, p99_upper=0.003, ok=True)
        rec = dict(
            frames=240,
            category="subtitles",
            fold_max=0,
            errors=err,
            subtitle_errors=err | dict(n=320 * 192 * 3 * 240),
            ok=True,
        )
        self.assertTrue(numerical(rec))
        with self.assertRaises(ValueError):
            numerical(rec | dict(subtitle_errors=None))
        with self.assertRaises(ValueError):
            numerical(rec | dict(errors=err | dict(p99_upper=0.008)))
