# Orders of instructions for small ARM cores

barfoo's assembly for cores that run instructions in the order given (Cortex-A55 and A510) is in orders found by these scripts:
hundreds come from a scheduler that knows what instructions cost, then the best are changed a little and timed, over and
over, on a real device. The scheduler alone was up to a third off.

Needed: Python, the Android NDK (`NDK`, or the newest in `~/Android/ndk`), and a 64-bit ARM Linux device over ssh that
lets programs count cycles (`perf_event_paranoid` of 2 or less) and has nothing else to do meanwhile.

- `ORDER_HOST`: the device, as ssh knows it. `ORDER_SMALL` and `ORDER_LARGE`: a small core's number and a large one's
  (2 and 6).
  `ORDER_HOST=adb` is a phone.
- `ORDER_CORE=a510`: orders for that core instead of an A55. They have files of their own, called `a510`, beside the others.
- `order.py list` names the loops, `order.py time` times them as they are in the source.
- `order.py find <loop> [seconds]` looks for a better order, says how it compares, and prints the lines for the source.
  A changed loop needs its tests on the device, on a small core.
- `costs.py` measures what pairs of instructions and chains of them cost, with `WHICH=1` on the large core. For another core begin here: `CLASH` in
  `sched.py` (`core` for the A510) and the latencies in the loops come from it.

What a loop does is in `make` in `wavpack.py`, `ahead.py`, `rice.py` and `dst.py`, and in `STEPS` in `words.py`: change it there, not in
the lines that come out. If it does something else than before, `present` in the same file still reads the old lines.

`arm32` has the same for the 32-bit loops, but only the scheduler: `wavpack.py`, `rice.py`, `dst.py <a|b> <seconds> <processes>`
and `dsd.py <two|one> <seconds> <processes>` print an order and the cycles they foretell.
