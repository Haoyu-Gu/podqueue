"""Unit and integration tests for shared-filesystem multi-node 8-GPU scheduler."""

import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gpu_scheduler as sched
import gpu_standby as sb


def _sample_node_meta(node, pool, image_group, tags, packages, avail=None, busy=0, reserved_for=None):
    avail = list(range(8)) if avail is None else list(avail)
    return {
        "cluster": "default",
        "node": node,
        "hostname": "compute-pod.local",
        "primary_ip": f"10.0.1.{10 + int(node[-2:]) if node[-2:].isdigit() else 99}",
        "boot": f"boot-{node}",
        "pid": 1000,
        "online": True,
        "updated_ts": time.time(),
        "pool": pool,
        "image_group": image_group,
        "tags": list(tags),
        "env": {"python": "3.10.15", "packages": dict(packages)},
        "available_gpus": avail,
        "busy_gpu_count": busy,
        "standby_gpus": [],
        "external_gpus": [],
        "reserved_for": reserved_for,
        "active_jobs": [],
    }


class TestSchedulerConstraintsAndConfig(unittest.TestCase):
    def test_version_and_pkg_matching(self):
        dit_pkgs = {"torch": "2.9.0+cu129", "transformers": "5.1.0", "diffusers": "0.27.2"}
        ar_pkgs = {"torch": "2.9.0+cu129", "transformers": "4.57.0", "diffusers": None}

        self.assertTrue(sched.match_pkg_spec("diffusers", dit_pkgs))
        self.assertFalse(sched.match_pkg_spec("diffusers", ar_pkgs))
        self.assertTrue(sched.match_pkg_spec("!diffusers", ar_pkgs))
        self.assertFalse(sched.match_pkg_spec("!diffusers", dit_pkgs))

        self.assertTrue(sched.match_pkg_spec("transformers>=5.0", dit_pkgs))
        self.assertFalse(sched.match_pkg_spec("transformers>=5.0", ar_pkgs))
        self.assertTrue(sched.match_pkg_spec("transformers<5.0", ar_pkgs))
        self.assertTrue(sched.match_pkg_spec("diffusers==0.27.2", dit_pkgs))
        self.assertTrue(sched.match_pkg_spec("torch>=2.9.0", dit_pkgs))

        with self.assertRaises(ValueError):
            sched.valid_pkg_spec("!diffusers>=0.27")

    def test_node_matches_job(self):
        n01 = _sample_node_meta(
            "N01", "dit", "tf51_diff027", ["dit", "transformers5", "diffusers"],
            {"torch": "2.9.0+cu129", "transformers": "5.1.0", "diffusers": "0.27.2"},
        )
        n03 = _sample_node_meta(
            "N03", "ar", "tf457_nodiff", ["ar", "transformers4"],
            {"torch": "2.9.0+cu129", "transformers": "4.57.0", "diffusers": None},
        )
        dit_job = {"pool": "dit", "require_pkgs": ["diffusers>=0.27", "transformers>=5.0"]}
        ar_job = {"pool": "ar", "require_pkgs": ["!diffusers", "transformers<5.0"]}
        either_job = {"pool": ["dit", "ar"], "require_pkgs": ["torch>=2.9.0"]}

        self.assertTrue(sched.node_matches_job(n01, dit_job))
        self.assertFalse(sched.node_matches_job(n03, dit_job))
        self.assertTrue(sched.node_matches_job(n03, ar_job))
        self.assertFalse(sched.node_matches_job(n01, ar_job))
        self.assertTrue(sched.node_matches_job(n01, either_job))
        self.assertTrue(sched.node_matches_job(n03, either_job))

    def test_packing_and_reservation_respect_pools(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = sched.ensure_queue_dirs(Path(tmp))
            n01 = _sample_node_meta(
                "N01", "dit", "tf51_diff027", ["dit"], {"diffusers": "0.27.2"}, avail=list(range(8)), busy=0
            )
            n03 = _sample_node_meta(
                "N03", "ar", "tf457_nodiff", ["ar"], {"diffusers": None}, avail=[2, 3, 4, 5, 6, 7], busy=2
            )
            now = time.time()
            # DiT 2-GPU job on N01 must NOT defer packing to busier AR peer N03
            dit_small = {
                "job_id": "j_dit_2",
                "num_gpus": 2,
                "pool": "dit",
                "created_ts": now,
            }
            self.assertFalse(
                sched.should_defer_for_packing(dit_small, list(range(8)), 0, [n03], now)
            )
            # Same-pool busier peer N02 DOES trigger packing deferral
            n02 = _sample_node_meta(
                "N02", "dit", "tf51_diff027", ["dit"], {"diffusers": "0.27.2"}, avail=[2, 3, 4, 5, 6, 7], busy=2
            )
            self.assertTrue(
                sched.should_defer_for_packing(dit_small, list(range(8)), 0, [n02], now)
            )
            # 8-GPU DiT job waiting > RESERVE_SECONDS must reserve N01, NOT N03
            dit_full = {
                "job_id": "j_dit_8",
                "num_gpus": 8,
                "pool": "dit",
                "created_ts": now - sched.RESERVE_SECONDS - 10,
            }
            self.assertIsNone(
                sched.reserve_node(dirs, n03, [(None, dit_full)], [2, 3, 4, 5, 6, 7], [n01], now)
            )
            self.assertEqual(
                sched.reserve_node(dirs, n01, [(None, dit_full)], list(range(8)), [n03], now),
                "j_dit_8",
            )

    def test_duplicate_node_lease_same_hostname(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = sched.ensure_queue_dirs(Path(tmp))
            peer = _sample_node_meta("N01", "dit", "tf51_diff027", ["dit"], {})
            peer["hostname"] = socket.gethostname()
            peer["primary_ip"] = "10.0.1.11"
            peer["boot"] = "boot-aaa"
            sched.atomic_write_json(dirs["status"] / "node_N01.json", peer)
            with mock.patch.object(sched, "boot_id", return_value="boot-bbb"):
                with self.assertRaises(RuntimeError):
                    sched.check_duplicate_node_lease(dirs, "N01", primary_ip="10.0.1.12")
            # Different IP alone also catches duplicate lease
            with mock.patch.object(sched, "boot_id", return_value="boot-aaa"):
                with self.assertRaises(RuntimeError):
                    sched.check_duplicate_node_lease(dirs, "N01", primary_ip="10.0.1.12")
            # Same boot + same IP + same host allowed (same Pod restart)
            with mock.patch.object(sched, "boot_id", return_value="boot-aaa"):
                sched.check_duplicate_node_lease(dirs, "N01", primary_ip="10.0.1.11")


class TestSchedulerCLIAndFeatures(unittest.TestCase):
    def _run_cli(self, argv):
        buf = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = sched.main(argv)
        return rc, buf.getvalue(), err.getvalue()

    def test_submit_dedup_show_ls_cancel_and_set_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = str(Path(tmp) / "q")
            # 1. set-node updates cluster_config.json
            rc, out, _ = self._run_cli([
                "--queue-dir", qdir, "set-node", "N01",
                "--pool", "ar", "--image-group", "custom_ar", "--tags", "ar,custom"
            ])
            self.assertEqual(rc, 0)
            self.assertIn("custom_ar", out)

            rc, out, _ = self._run_cli(["--queue-dir", qdir, "config", "--json"])
            self.assertEqual(rc, 0)
            cfg = json.loads(out)["config"]
            self.assertEqual(cfg["nodes"]["N01"]["pool"], "ar")

            # 2. Submit with dedup-key and pool/pkg constraints
            rc, out, _ = self._run_cli([
                "--queue-dir", qdir, "submit",
                "--agent", "01",
                "--name", "dit_eval",
                "--num-gpus", "2",
                "--pool", "dit",
                "--require-pkg", "diffusers>=0.27,transformers>=5.0",
                "--dedup-key", "dit-eval-v1",
                "--cmd", "echo hello",
            ])
            self.assertEqual(rc, 0)
            jid = next(line.split("=", 1)[1].strip() for line in out.splitlines() if line.startswith("Submitted job_id="))

            # 3. Duplicate submit returns rc=2 by default, rc=0 with --dedup-return-existing
            rc, out, _ = self._run_cli([
                "--queue-dir", qdir, "submit",
                "--agent", "01",
                "--name", "dit_eval",
                "--dedup-key", "dit-eval-v1",
                "--cmd", "echo hello",
            ])
            self.assertEqual(rc, 2)
            self.assertIn(f"DEDUP_HIT existing_job_id={jid}", out)

            rc, out, _ = self._run_cli([
                "--queue-dir", qdir, "submit",
                "--agent", "01",
                "--name", "dit_eval",
                "--dedup-key", "dit-eval-v1",
                "--dedup-return-existing",
                "--cmd", "echo hello",
            ])
            self.assertEqual(rc, 0)
            self.assertIn(jid, out)

            # 4. check-dup JSON
            rc, out, _ = self._run_cli(["--queue-dir", qdir, "check-dup", "--dedup-key", "dit-eval-v1", "--json"])
            self.assertEqual(rc, 0)
            matches = json.loads(out)["matches"]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["job_id"], jid)

            # 5. show --json & ls --json
            rc, out, _ = self._run_cli(["--queue-dir", qdir, "show", jid, "--json"])
            self.assertEqual(rc, 0)
            info = json.loads(out)
            self.assertEqual(info["queue_state"], "pending")
            self.assertEqual(info["pool"], "dit")
            self.assertEqual(info["require_pkgs"], ["diffusers>=0.27", "transformers>=5.0"])

            rc, out, _ = self._run_cli(["--queue-dir", qdir, "ls", "--json"])
            self.assertEqual(rc, 0)
            ls_data = json.loads(out)
            self.assertEqual(ls_data["cluster"], "default")
            self.assertEqual(len(ls_data["pending"]), 1)

            # 6. DAG downstream submit
            rc, out, _ = self._run_cli([
                "--queue-dir", qdir, "submit",
                "--agent", "01",
                "--name", "post_step",
                "--after-ok", jid,
                "--workflow-id", "wf_test",
                "--cmd", "echo after",
            ])
            self.assertEqual(rc, 0)
            jid2 = next(line.split("=", 1)[1].strip() for line in out.splitlines() if line.startswith("Submitted job_id="))
            rc, out, _ = self._run_cli(["--queue-dir", qdir, "show", jid2, "--json"])
            self.assertEqual(json.loads(out)["dep_state"], "wait")

            # 7. Cancel upstream
            rc, out, _ = self._run_cli(["--queue-dir", qdir, "cancel", jid])
            self.assertEqual(rc, 0)
            rc, out, _ = self._run_cli(["--queue-dir", qdir, "show", jid, "--json"])
            self.assertEqual(json.loads(out)["queue_state"], "failed")

    def test_hot_reload_cluster_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = sched.ensure_queue_dirs(Path(tmp))
            cfg_path = dirs["root"] / "cluster_config.json"
            sched.atomic_write_json(cfg_path, {
                "cluster": "default",
                "nodes": {"N01": {"pool": "dit", "image_group": "tf51_diff027", "tags": ["dit"]}},
            })
            pool_mock = mock.MagicMock()
            s = sched.Scheduler(
                "N01", dirs, pool_mock, no_standby=True,
                config_path=cfg_path,
                node_env={"python": "3.10.15", "packages": {"transformers": "5.1.0", "diffusers": "0.27.2"}},
                primary_ip="10.0.1.11",
            )
            self.assertEqual(s.pool_name, "dit")
            # Update config file (bump mtime explicitly so fast filesystems detect change)
            sched.atomic_write_json(cfg_path, {
                "cluster": "default",
                "nodes": {"N01": {"pool": "ar", "image_group": "tf51_ar", "tags": ["ar"]}},
            })
            st = cfg_path.stat()
            os.utime(cfg_path, (st.st_atime + 2, st.st_mtime + 2))
            s.refresh_profile()
            self.assertEqual(s.pool_name, "ar")
            self.assertEqual(s.image_group, "tf51_ar")
            self.assertEqual(s.tags, ["ar"])

    def test_offline_handoff_requeue_receipt_and_max_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = sched.ensure_queue_dirs(Path(tmp))
            now = time.time()
            # 1. Put a running ticket on N04 (still online -> must NOT hand off)
            jid1 = "20261224_170000_01_job1_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            att1 = "1" * 32
            job1 = {
                "job_id": jid1,
                "name": "job1",
                "agent": "01",
                "num_gpus": 2,
                "preferred_gpus": None,
                "node": None,
                "pool": "ar",
                "cmd": "echo hi",
                "cwd": tmp,
                "env": {},
                "priority": 50,
                "estimated_minutes": 10,
                "timeout_minutes": 0,
                "max_handoffs": 1,
                "created_ts": now - 300,
                "status": "running",
                "assigned_node": "N04",
                "assigned_gpus": [0, 1],
                "attempt": att1,
                "pid": 99999,
                "start_ticks": 12345,
                "boot": "boot-dead",
                "host": "compute-pod.local",
            }
            sched.atomic_write_json(dirs["running"] / f"N04.{jid1}.json", job1)
            n04_status = _sample_node_meta("N04", "ar", "tf457_nodiff", ["ar"], {})
            n04_status["updated_ts"] = now
            sched.atomic_write_json(dirs["status"] / "node_N04.json", n04_status)

            # Still online -> nothing handed off
            self.assertEqual(sched.sweep_offline_handoffs(dirs, "N03", now), [])
            self.assertTrue((dirs["running"] / f"N04.{jid1}.json").exists())

            # Stale only 60s (< 180s) -> still wait
            n04_status["updated_ts"] = now - 60
            sched.atomic_write_json(dirs["status"] / "node_N04.json", n04_status)
            self.assertEqual(sched.sweep_offline_handoffs(dirs, "N03", now), [])

            # Offline 200s (>= 180s) -> requeued to pending + abort marker written
            n04_status["updated_ts"] = now - 200
            sched.atomic_write_json(dirs["status"] / "node_N04.json", n04_status)
            outcomes = sched.sweep_offline_handoffs(dirs, "N03", now)
            self.assertEqual(outcomes, [("requeued", jid1, "N04")])
            self.assertTrue((dirs["pending"] / f"{jid1}.json").exists())
            self.assertTrue(sched.abort_file(dirs, att1).exists())
            requeued = sched.read_json(dirs["pending"] / f"{jid1}.json")
            self.assertEqual(requeued["handoff_count"], 1)
            self.assertTrue(requeued["resume"])
            self.assertNotIn("assigned_node", requeued)

            # 2. Simulate running again and dying -> max_handoffs=1 exhausted -> failed
            att2 = "2" * 32
            requeued.update(status="running", assigned_node="N04", assigned_gpus=[0, 1], attempt=att2)
            os.rename(dirs["pending"] / f"{jid1}.json", dirs["running"] / f"N04.{jid1}.json")
            sched.atomic_write_json(dirs["running"] / f"N04.{jid1}.json", requeued)
            outcomes2 = sched.sweep_offline_handoffs(dirs, "N03", now)
            self.assertEqual(outcomes2, [("failed", jid1, "N04")])
            self.assertTrue((dirs["failed"] / f"{jid1}.json").exists())

            # 3. Running ticket whose receipt already exists (rc=0) -> recovered to done/
            jid2 = "20261224_170001_01_job2_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
            att3 = "3" * 32
            job2 = dict(job1, job_id=jid2, attempt=att3, handoff_count=0)
            sched.atomic_write_json(dirs["running"] / f"N04.{jid2}.json", job2)
            sched.atomic_write_json(
                sched.receipt(dirs, att3),
                {"attempt": att3, "exit_code": 0, "finish_reason": "exited", "finished_ts": now - 190},
            )
            outcomes3 = sched.sweep_offline_handoffs(dirs, "N03", now)
            self.assertEqual(outcomes3, [("done", jid2, "N04")])
            self.assertTrue((dirs["done"] / f"{jid2}.json").exists())

            # 4. Manual CLI handoff with --clear-node unpins a N04-pinned job
            jid3 = "20261224_170002_01_job3_cccccccccccccccccccccccccccccccc"
            att4 = "4" * 32
            job3 = dict(job1, job_id=jid3, node="N04", attempt=att4, max_handoffs=2)
            sched.atomic_write_json(dirs["running"] / f"N04.{jid3}.json", job3)
            rc, out, _ = self._run_cli(["--queue-dir", tmp, "handoff", "N04", "--clear-node"])
            self.assertEqual(rc, 0)
            self.assertIn(f"{jid3}: requeued", out)
            unpinned = sched.read_json(dirs["pending"] / f"{jid3}.json")
            self.assertIsNone(unpinned["node"])

    def test_nvidia_parser_wave_config_prefer_node_prune_top_and_retries(self):
        # 1. NVIDIA dual-backend parser (4-GPU node)
        gpu_csv = (
            "0, GPU-aaa, 12000, 81920, 85\n"
            "1, GPU-bbb, 0, 81920, 0\n"
            "2, GPU-ccc, 0, 81920, 0\n"
            "3, GPU-ddd, 4096, 81920, 40\n"
        )
        app_csv = "GPU-aaa, 4101\nGPU-ddd, 4102\n"
        devs = sb.parse_nvidia(gpu_csv, app_csv)
        self.assertEqual(sorted(devs), [0, 1, 2, 3])
        self.assertEqual(devs[0], (12000, 81920, 85, {4101}))
        self.assertTrue(sb.card_free(devs[1]))
        self.assertFalse(sb.card_free(devs[3]))

        # 2. Wave mode validation
        sb.check_config(30, 0.80, 4096, "wave")
        with self.assertRaises(ValueError):
            sb.check_config(30, 0.80, 4096, "invalid")

        # 3. Prefer-node soft affinity & diagnose_waiting
        now = time.time()
        n01 = _sample_node_meta("N01", "dit", "tf51_diff027", ["dit"], {}, avail=[0, 1, 2, 3])
        n02 = _sample_node_meta("N02", "dit", "tf51_diff027", ["dit"], {}, avail=[0, 1, 2, 3])
        soft_job = {"job_id": "j_soft", "num_gpus": 2, "pool": "dit", "prefer_node": "N02", "created_ts": now}
        self.assertTrue(sched.should_defer_for_prefer_node(soft_job, "N01", [n02], now))
        self.assertFalse(sched.should_defer_for_prefer_node(soft_job, "N02", [n01], now))
        # After 6s, N01 no longer defers
        self.assertFalse(sched.should_defer_for_prefer_node(soft_job, "N01", [n02], now + 7.0))

        pinned_busy = {"job_id": "j_pin", "num_gpus": 8, "node": "N01", "pool": "dit"}
        self.assertIn("pinned_node_busy(N01", sched.diagnose_waiting(pinned_busy, "ready", "", [n01, n02], now))

        # 4. prune-nodes & top --once & fast recent results & auto-retry collect
        with tempfile.TemporaryDirectory() as tmp:
            dirs = sched.ensure_queue_dirs(Path(tmp))
            stale = _sample_node_meta("N99", "dit", "tf51_diff027", ["dit"], {})
            stale["updated_ts"] = now - 7200
            stale["online"] = False
            sched.atomic_write_json(dirs["status"] / "node_N99.json", stale)
            sched.atomic_write_json(dirs["status"] / "node_N01.json", n01)

            rc, out, _ = self._run_cli(["--queue-dir", tmp, "prune-nodes", "--older-than", "3600"])
            self.assertEqual(rc, 0)
            self.assertIn("Pruned node_N99.json", out)
            self.assertFalse((dirs["status"] / "node_N99.json").exists())
            self.assertTrue((dirs["status"] / "node_N01.json").exists())

            rc, out, _ = self._run_cli(["--queue-dir", tmp, "top", "--once"])
            self.assertEqual(rc, 0)
            self.assertIn("Node N01", out)

            # Fast recent results respects limit
            for k in range(15):
                jid = f"20261224_1800{k:02d}_01_fast_{k:032d}"
                sched.atomic_write_json(
                    dirs["done"] / f"{jid}.json",
                    {"job_id": jid, "status": "done", "exit_code": 0, "finish_reason": "exited", "finished_ts": now + k},
                )
            rec = sched.load_recent_results(dirs, limit=5)
            self.assertEqual(len(rec), 5)
            self.assertGreater(rec[0]["finished_ts"], rec[-1]["finished_ts"])

            # Retry on non-zero exit requeues with backoff
            jid_rt = "20261224_181000_01_flaky_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            att = "a" * 32
            rjob = {
                "job_id": jid_rt, "name": "flaky", "agent": "01", "num_gpus": 1,
                "cmd": "exit 1", "cwd": tmp, "env": {}, "priority": 50,
                "estimated_minutes": 5, "timeout_minutes": 0, "max_retries": 2,
                "retry_delay_sec": 5, "created_ts": now, "status": "running",
                "assigned_node": "N01", "assigned_gpus": [0], "attempt": att,
            }
            rpath = dirs["running"] / f"N01.{jid_rt}.json"
            sched.atomic_write_json(rpath, rjob)
            sched.atomic_write_json(
                sched.receipt(dirs, att),
                {"attempt": att, "exit_code": 1, "finish_reason": "exited", "finished_ts": now},
            )
            s = sched.Scheduler("N01", dirs, mock.MagicMock(), no_standby=True, node_env={"python": "3.10", "packages": {}}, primary_ip="10.0.1.11")
            tkt = sched.Ticket(rjob, rpath, [0], phase="running")
            s.collect(tkt)
            self.assertEqual(tkt.job["status"], "pending")
            self.assertEqual(tkt.job["retry_count"], 1)
            self.assertTrue(tkt.job["resume"])
            self.assertGreater(tkt.job["not_before_ts"], now)


@unittest.skipUnless(sys.platform == "linux", "Linux-only abstract socket & /proc integration test")
class TestSchedulerLinuxIntegration(unittest.TestCase):
    def test_pool_isolation_and_dag_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = sched.ensure_queue_dirs(Path(tmp))
            cfg_path = dirs["root"] / "cluster_config.json"
            sched.atomic_write_json(cfg_path, {
                "cluster": "default",
                "nodes": {
                    "N01": {"pool": "dit", "image_group": "tf51_diff027", "tags": ["dit", "diffusers"]},
                    "N03": {"pool": "ar", "image_group": "tf457_nodiff", "tags": ["ar"]},
                },
            })
            marker = Path(tmp) / "ran.txt"
            # Submit a DiT job + downstream job
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sched.main([
                    "--queue-dir", tmp, "submit",
                    "--agent", "01", "--name", "step1", "--pool", "dit",
                    "--require-pkg", "diffusers>=0.27",
                    "--cmd", f"echo $FSSCHED_NODE:$FSSCHED_POOL:$FSSCHED_CLUSTER > {marker}",
                ])
            self.assertEqual(rc, 0)
            j1 = next(l.split("=", 1)[1].strip() for l in buf.getvalue().splitlines() if l.startswith("Submitted job_id="))

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc = sched.main([
                    "--queue-dir", tmp, "submit",
                    "--agent", "01", "--name", "step2", "--pool", "ar",
                    "--after-ok", j1,
                    "--cmd", f"echo $FSSCHED_NODE:$FSSCHED_POOL >> {marker}",
                ])
            self.assertEqual(rc, 0)
            j2 = next(l.split("=", 1)[1].strip() for l in buf2.getvalue().splitlines() if l.startswith("Submitted job_id="))

            idle_devs = {i: (0, 98304, 0, set()) for i in sb.GPUS}
            # Isolate socket namespace for test
            test_prefix = f"\0fssched.test.{os.getpid()}.{time.time_ns()}."
            with mock.patch.object(sb, "PREFIX", test_prefix), mock.patch.object(
                sb, "scan_compute_procs", return_value=set()
            ):
                pool_dit = sb.WorkerPool(30, 0.80, 4096)
                pool_ar = sb.WorkerPool(30, 0.80, 4096)
                s_ar = sched.Scheduler(
                    "N03", dirs, pool_ar, no_standby=True, config_path=cfg_path,
                    node_env={"python": "3.10.15", "packages": {"transformers": "4.57.0", "diffusers": None}},
                    primary_ip="10.0.1.13",
                )
                s_dit = sched.Scheduler(
                    "N01", dirs, pool_dit, no_standby=True, config_path=cfg_path,
                    node_env={"python": "3.10.15", "packages": {"transformers": "5.1.0", "diffusers": "0.27.2"}},
                    primary_ip="10.0.1.11",
                )
                # Tick AR first: must NOT claim j1 (dit) or j2 (waiting on j1)
                now = time.monotonic()
                s_ar.tick(now, (now, idle_devs))
                self.assertEqual(len(s_ar.jobs), 0)

                # Tick DiT until j1 completes
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not (dirs["done"] / f"{j1}.json").exists():
                    now = time.monotonic()
                    s_dit.tick(now, (now, idle_devs))
                    time.sleep(0.05)
                self.assertTrue((dirs["done"] / f"{j1}.json").exists(), "j1 did not finish on N01")

                # Now tick AR until j2 completes
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not (dirs["done"] / f"{j2}.json").exists():
                    now = time.monotonic()
                    s_ar.tick(now, (now, idle_devs))
                    time.sleep(0.05)
                self.assertTrue((dirs["done"] / f"{j2}.json").exists(), "j2 did not finish on N03")
                s_dit.close()
                s_ar.close()

            lines = marker.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines, ["N01:dit:default", "N03:ar"])

    def test_set_priority_in_place_and_top_overtime_progress(self):
        with tempfile.TemporaryDirectory() as td:
            qdir = Path(td) / "queue"
            dirs = sched.ensure_queue_dirs(qdir)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                sched.main(["--queue-dir", str(qdir), "submit", "--name", "j_low", "--priority", "30", "--workflow-id", "wf_p", "--cmd", "echo 1"])
                sched.main(["--queue-dir", str(qdir), "submit", "--name", "j_mid", "--priority", "50", "--workflow-id", "wf_p", "--cmd", "echo 2"])
                sched.main(["--queue-dir", str(qdir), "submit", "--name", "j_other", "--priority", "40", "--no-util-boost", "--cmd", "echo 3"])
            jids = [l.split("job_id=", 1)[1].split()[0] for l in buf.getvalue().splitlines() if "job_id=" in l]
            j_low, j_mid, j_other = jids
            self.assertTrue(sched.read_json(dirs["pending"] / f"{j_other}.json")["no_util_boost"])

            # Single positional reprioritize
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = sched.main(["--queue-dir", str(qdir), "set-priority", j_low, "90", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out.getvalue())["updated"][0]["priority"], 90)
            self.assertEqual([j["job_id"] for _, j in sched.list_pending_jobs(dirs["pending"], readonly=True)][0], j_low)

            # Workflow batch reprioritize via alias
            out2 = io.StringIO()
            with contextlib.redirect_stdout(out2):
                rc2 = sched.main(["--queue-dir", str(qdir), "reprioritize", "--workflow-id", "wf_p", "-p", "75", "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(sorted(x["job_id"] for x in json.loads(out2.getvalue())["updated"]), sorted([j_low, j_mid]))

            # Running job rejection & no resurrection
            os.rename(dirs["pending"] / f"{j_other}.json", dirs["running"] / f"N01.{j_other}.json")
            out3 = io.StringIO()
            with contextlib.redirect_stdout(out3):
                rc3 = sched.main(["--queue-dir", str(qdir), "set-priority", j_other, "99", "--json"])
            self.assertEqual(rc3, 1)
            self.assertFalse((dirs["pending"] / f"{j_other}.json").exists())

            # Verify progress bar overtime (>100%) rendering
            self.assertIn("135%", sched._progress_bar(810, 10))
            self.assertIn("!!!!!!!!!!", sched._progress_bar(810, 10))
            self.assertIn("50%", sched._progress_bar(300, 10))

    def test_util_boost_low_util_vram_guard_and_high_util_yield(self):
        pool = sb.WorkerPool(
            quiet=30,
            ratio=0.80,
            size=4096,
            gpus=tuple(range(8)),
            util_boost=True,
            util_floor=50,
            boost_quiet=10,
            boost_duty=0.65,
            boost_size=2048,
        )

        def fake_spawn(gpu_id, matmul_size, duty):
            p = mock.MagicMock()
            p.pid = 9000 + gpu_id
            p.poll.return_value = None
            p.stdin = mock.MagicMock()
            p.stdin.closed = False
            return p

        def make_devs(gpu0_used, gpu0_util, gpu0_pids):
            devs = {i: (0, 98304, 0, set()) for i in range(8)}
            devs[0] = (gpu0_used, 98304, gpu0_util, set(gpu0_pids))
            return devs

        with mock.patch.object(sb, "spawn_boost_worker", side_effect=fake_spawn), \
             mock.patch.object(sb, "active", side_effect=lambda k: k == 0), \
             mock.patch.object(sb, "reap_many"):
            pool.manage_boost(100.0, make_devs(20480, 20, {500}), {0})
            self.assertNotIn(0, pool.boosters)
            pool.manage_boost(110.0, make_devs(20480, 20, {500}), {0})
            self.assertIn(0, pool.boosters)
            # Booster PID must not be flagged as external
            self.assertEqual(pool.observe(make_devs(22000, 72, {500, 9000}), {0}, {500: {0}}), set())
            # VRAM spike -> immediate OOM guard yield
            pool.manage_boost(112.0, make_devs(88500, 70, {500, 9000}), {0})
            self.assertNotIn(0, pool.boosters)
            pool.retiring_boosters.clear()
            # After 60s cooldown, respawn then yield on sustained high util >= 92%
            pool.manage_boost(175.0, make_devs(20480, 15, {500}), {0})
            pool.manage_boost(185.0, make_devs(20480, 15, {500}), {0})
            self.assertIn(0, pool.boosters)
            pool.manage_boost(190.0, make_devs(30000, 95, {500, 9000}), {0})
            pool.manage_boost(205.0, make_devs(30000, 96, {500, 9000}), {0})
            self.assertNotIn(0, pool.boosters)


if __name__ == "__main__":
    unittest.main()
