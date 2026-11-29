"""Recorder fault checks, run inside a simulator container started by `revolve sim --task T --no-autostart` (see
conftest.py, test_bag_fault_slow_dead.py, test_bag_fault_first.py): prints one RESULT JSON line. The rosbag2 recorder
(`ros2 bag record --start-paused ...`, its own process in this container) is frozen with SIGSTOP, which is how a hung
recorder looks to the evaluator; SIGCONT lets it go on. Uses only /evaluator/start, /evaluator/state,
/evaluator/result, /simulator/reset, /clock, the result files and revolve_common.sim_client.SimClient.

  slow:       one normal episode first (so the frozen call is `record`, not the launch recording's stop), then
              freeze the recorder, SIGCONT after --delay s wall, /evaluator/start (sim time before the call and at
              the reply, wall time of the call); the episode ended by /simulator/reset; its result file and bag.
  dead_mid:   a normal episode, the recorder frozen 1 s in (left frozen), the episode ended by /simulator/reset; its
              result file, the state's fault, another /evaluator/start, SimClient.start_episode().
  dead_first: the recorder frozen before the first /evaluator/start (its reply); the state's fault after it;
              SimClient.start_episode().

  python3 check_bag_fault.py --scene S --robot R --mode slow|dead_mid|dead_first [--delay 3]
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from std_srvs.srv import Trigger

from check_contract import open_error
from revolve_common.sim_client import SimClient
from revolve_common.sim_session import SimFault


def recorder_pids():
    """The pids whose argv runs `ros2 bag record` with --start-paused (the argv list: not this script, not a shell
    whose command line merely contains the words)."""
    pids = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            argv = [a.decode(errors='replace') for a in (p / 'cmdline').read_bytes().split(b'\0') if a]
        except OSError:
            continue
        run = any(os.path.basename(argv[i]) == 'ros2' and argv[i + 1:i + 3] == ['bag', 'record']
                  for i in range(len(argv) - 2))
        if run and '--start-paused' in argv:
            pids.append(int(p.name))
    return pids


def signal_recorder(sig):
    pids = recorder_pids()
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
    return pids


def read_json(path, wall=5.0):
    """The parsed file (retried briefly if it does not parse yet) -> (dict or None, error text or None)."""
    w0, err = time.time(), None
    while time.time() - w0 < wall:
        try:
            return json.loads(Path(path).read_text()), None
        except (OSError, ValueError) as e:
            err = f'{type(e).__name__}: {e}'
            time.sleep(0.1)
    return None, err


def fault_of(st):
    return st.get('fault') if st else None


def describe_raise(fn):
    """Run fn -> what happened: returned value, or the raised SimFault (kind, detail, exit code) or other error."""
    w0 = time.time()
    try:
        out = {'returned': fn()}
    except SimFault as e:
        out = {'raised': 'SimFault', 'kind': e.kind, 'detail': e.detail, 'exit_code': e.exit_code,
               'from_exit': getattr(SimFault.from_exit(e.exit_code), 'kind', None)}
    except Exception as e:  # noqa: BLE001
        out = {'raised': type(e).__name__, 'message': str(e)}
    out['wall_s'] = round(time.time() - w0, 3)
    return out


class Check(Node):
    def __init__(self):
        super().__init__('check_bag_fault')
        self.lock = threading.Lock()
        self.clock, self.states, self.result = None, [], None
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.create_subscription(String, '/evaluator/state', self.on_state, 50)
        self.create_subscription(String, '/evaluator/result', self.on_result,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.start_cli = self.create_client(Trigger, '/evaluator/start')
        self.reset_cli = self.create_client(Trigger, '/simulator/reset')

    def on_clock(self, m):
        with self.lock:
            self.clock = m.clock.sec + m.clock.nanosec * 1e-9

    def on_state(self, m):
        with self.lock:
            self.states.append(json.loads(m.data))

    def on_result(self, m):
        with self.lock:
            self.result = json.loads(m.data)

    def now(self):
        """The latest sim time [s] from /clock."""
        with self.lock:
            return self.clock

    def state(self):
        with self.lock:
            return self.states[-1] if self.states else None

    def wait_for(self, pred, wall_timeout):
        w0 = time.time()
        while not pred() and time.time() - w0 < wall_timeout:
            time.sleep(0.02)
        return bool(pred())

    def call(self, cli, wall):
        """A Trigger call -> {done, success, message, t_ask, t_reply (sim s right before the call / at the reply),
        wall_s, w_reply (epoch s of the reply)}."""
        assert cli.wait_for_service(timeout_sec=30), f'no {cli.srv_name}'
        box = {}
        out = {'t_ask': self.now()}
        w0 = time.time()
        f = cli.call_async(Trigger.Request())
        f.add_done_callback(lambda _: box.update(t=self.now(), w=time.time()))
        out['done'] = self.wait_for(f.done, wall)
        if out['done']:
            self.wait_for(lambda: 'w' in box, 1.0)
            w = box.get('w', time.time())
            out.update(success=f.result().success, message=f.result().message, t_reply=box.get('t', self.now()),
                       w_reply=w, wall_s=round(w - w0, 3))
        else:
            out['wall_s'] = round(time.time() - w0, 3)
        return out

    def wait_ready(self, wall):
        return self.wait_for(lambda: (s := self.state()) is not None and s['ready'], wall)

    def start(self, wall=40):
        """/evaluator/start -> the call's record, with 'episode' (n of "episode <n>", else None)."""
        with self.lock:
            self.result = None
        out = self.call(self.start_cli, wall)
        out['episode'] = None
        if out['done'] and out['success']:
            try:
                out['episode'] = int(out['message'].split()[-1])
            except (ValueError, IndexError):
                pass
        return out

    def end_by_reset(self, k, wall):
        """/simulator/reset ends episode k -> the reset reply, the topic result of k, its result file (waited for
        up to `wall` s wall from the reset), then ready with resets above the value before (60 s, not fatal)."""
        st = self.state()
        before = st['resets'] if st else 0
        w0 = time.time()
        out = {'reset': self.call(self.reset_cli, 60)}
        got = self.wait_for(lambda: (r := self.result) is not None and r.get('episode') == k,
                            max(0.0, wall - (time.time() - w0)))
        with self.lock:
            res = self.result if got else None
        out['topic_result'] = res
        out['file_result'], out['file_error'], out['file_wall_s'] = None, None, None
        if res is not None:
            rf = Path(res['result_file'])
            if self.wait_for(rf.is_file, max(0.0, wall - (time.time() - w0))):
                out['file_wall_s'] = round(time.time() - w0, 3)
                out['file_result'], out['file_error'] = read_json(rf)
            else:
                out['file_error'] = f'no result file {rf} after {wall} s'
        with self.lock:
            n0 = len(self.states)
        out['ready_after_reset'] = self.wait_for(
            lambda: any(s['ready'] and s['resets'] > before for s in self.states_since(n0 - 1)), 60)
        return out

    def states_since(self, i):
        with self.lock:
            return list(self.states[max(0, i):])


def run_dir_of(res):
    return Path(res['result_file']).parent if res and res.get('result_file') else None


def slow(n, delay):
    out = {'ready': n.wait_ready(60)}
    n.wait_for(lambda: n.now() is not None, 10)
    out['warmup'] = n.start(40)             # the first start also stops the launch's recording: not the call to freeze
    if out['warmup']['episode'] is not None:
        w = n.end_by_reset(out['warmup']['episode'], 30)
        f = w['file_result']                # an older sim's result has no bag_error key: that means fine
        out['warmup'].update(file=f is not None, bag=(f or {}).get('bag'), bag_error=(f or {}).get('bag_error'),
                             ready_after_reset=w['ready_after_reset'])
    out['state_before'] = n.state()
    out['recorder_pids'] = signal_recorder(signal.SIGSTOP)
    timer = threading.Timer(delay, signal_recorder, (signal.SIGCONT,))
    timer.start()
    try:
        out['start'] = n.start(40)
    finally:
        timer.join()
        signal_recorder(signal.SIGCONT)       # never leave it frozen for the next check
    k = out['start']['episode']
    if k is not None:
        out.update(n.end_by_reset(k, 30))
        f = out['file_result']
        out['bag_open_error'] = open_error(f['bag']) if f and f.get('bag') else None
        out['bag_expected'] = str(run_dir_of(f) / f'episode_{k}_bag') if f else None
    out['state_after'] = n.state()
    return out


def dead_mid(n):
    out = {'ready': n.wait_ready(60)}
    out['state_before'] = n.state()
    out['start'] = n.start(40)
    k = out['start']['episode']
    if k is None:
        return out
    time.sleep(1.0)
    out['recorder_pids'] = signal_recorder(signal.SIGSTOP)      # left frozen: a recorder that died mid-episode
    out.update(n.end_by_reset(k, 30))
    rd = run_dir_of(out['file_result'] or out['topic_result'])
    if rd is not None:
        bag_dir = rd / f'episode_{k}_bag'
        out['bag_dir'], out['bag_dir_exists'] = str(bag_dir), bag_dir.exists()
        named = {}
        for p in sorted(rd.glob('episode_*.json')):
            d, err = read_json(p, 1.0)
            named[p.name] = d.get('bag') if d else f'unreadable: {err}'
        out['named_bags'] = named
    n.wait_for(lambda: (fault_of(n.state()) or {}).get('kind') == 'bag_fault', 5)
    out['state_after'] = n.state()
    out['start_again'] = n.start(40)
    c = SimClient(n, rd)
    out['client_state'] = n.wait_for(lambda: c.state() is not None, 10)
    out['client_start'] = describe_raise(c.start_episode)
    return out


def dead_first(n):
    out = {'ready': n.wait_ready(60)}
    c = SimClient(n, None)
    out['client_state'] = n.wait_for(lambda: c.state() is not None, 10)
    out['state_before'] = n.state()
    out['recorder_pids'] = signal_recorder(signal.SIGSTOP)      # left frozen: dead before the first episode
    out['start'] = n.start(40)
    n.wait_for(lambda: (fault_of(n.state()) or {}).get('kind') == 'bag_fault', 5)
    out['state_fault'] = n.state()
    out['client_start'] = describe_raise(c.start_episode)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--robot', required=True)
    ap.add_argument('--mode', choices=('slow', 'dead_mid', 'dead_first'), required=True)
    ap.add_argument('--delay', type=float, default=3.0)
    a = ap.parse_args()
    rclpy.init()
    n = Check()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        out = {'slow': lambda: slow(n, a.delay), 'dead_mid': lambda: dead_mid(n), 'dead_first': lambda: dead_first(n)}[
            a.mode]()
    except Exception as e:  # noqa: BLE001  (reported, the host test fails on it)
        out = {'error': f'{type(e).__name__}: {e}'}
    print('RESULT ' + json.dumps(out, default=str))
    ex.shutdown()
    rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
