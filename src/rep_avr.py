"""Experiment 4, step 1: published AVR PID gains under PIDBench rules.

For each published controller:
  (a) the paper's own setting: ideal PID (Kp + Ki/s + Kd s), derivative on the error,
      unit setpoint step; overshoot, settling time (2%), ITSE and IAE. This checks
      that our AVR model reproduces the published step response.
  (b) PIDBench rules: filtered PID (Tf = Td/10), derivative on measurement;
      Ms, Nyquist stability, noise gain, IAE on the PIDBench AVR scenario.
  (c) a fair optimizer at the SAME Ms and noise gain (DE, 5000 evaluations, 3 seeds):
      how far is the published controller from the best controller with its own
      robustness?
"""
import os
import sys
import json
import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pidbench_full as pb

GAINS = [  # name, source, Kp, Ki, Kd  (as tabulated in Mojumder & Roy 2024, arXiv 2409.00538, Table 4)
    ("PSO", "Gaing 2004", 1.7774, 0.3827, 0.3184),
    ("ABC", "Gozde & Taplamacioglu 2011", 1.6524, 0.4083, 0.3654),
    ("DE", "Chiha et al. 2012", 1.9499, 0.4430, 0.3427),
    ("BBO", "Guvenc et al. 2016", 1.2464, 0.5893, 0.4562),
    ("CS", "Bingul & Karahan 2018", 0.6198, 0.4165, 0.2127),
    ("SCA", "Hekimoglu 2019", 0.9826, 0.8337, 0.4982),
    ("IKA", "Ekinci & Hekimoglu 2019", 1.0426, 1.0093, 0.5999),
    ("TSA", "Kose 2020", 1.1281, 0.9567, 0.5671),
]

# AVR: amplifier 10/(0.1s+1), exciter 1/(0.4s+1), generator 1/(s+1), sensor 1/(0.01s+1)
G_NUM = [10.0]
G_DEN = np.polymul(np.polymul([0.1, 1], [0.4, 1]), [1.0, 1])
H_DEN = [0.01, 1]


def paper_step(Kp, Ki, Kd, tend=10.0):
    """Ideal PID, unit step; Vt/Vref = C G / (1 + C G H)."""
    Cn, Cd = [Kd, Kp, Ki], [1.0, 0.0]
    num = np.polymul(np.polymul(Cn, G_NUM), H_DEN)
    den = np.polyadd(np.polymul(np.polymul(Cd, G_DEN), H_DEN), np.polymul(Cn, G_NUM))
    t = np.linspace(0, tend, 20001)
    _, y = signal.step((num, den), T=t)
    e = 1.0 - y
    os_ = max(0.0, (y.max() - 1.0) * 100)
    out = np.where(np.abs(e) > 0.02)[0]
    ts = t[out[-1] + 1] if out.size and out[-1] + 1 < t.size else (np.nan if out.size else 0.0)
    dt = t[1] - t[0]
    return dict(overshoot=os_, ts=ts, ITSE=float(np.sum(t * e ** 2) * dt),
                IAE=float(np.sum(np.abs(e)) * dt))


def ms_ideal(pl, Kp, Ki, Kd):
    s = 1j * pl["w"]
    C = Kp + Ki / s + Kd * s
    return float(np.max(np.abs(1.0 / (1.0 + C * pl["Gjw"]))))


def main():
    spec = [s for s in pb.tier3() if s["id"] == "T3/AVR"][0]
    pl = pb.build(spec)
    rows = []
    for name, src, Kp, Ki, Kd in GAINS:
        ps = paper_step(Kp, Ki, Kd)
        iae, ms, ng, tail = pb.evaluate(pl, Kp, Ki, Kd)
        st, _ = pb.nyquist_stable(pl, Kp, Ki, Kd)
        ms_id = ms_ideal(pl, Kp, Ki, Kd)
        best = []
        for seed in range(3):
            k = pb.run_de(pl, "PID", ms * 1.0001, seed, 5000, noise_max=ng * 1.0001)
            bi, bms, bng, btail = pb.evaluate(pl, *k[:3])
            best.append((bi, k[:3], bms, bng))
        bi = float(np.median([b[0] for b in best]))
        bk = min(best)[1]
        rows.append(dict(name=name, src=src, Kp=Kp, Ki=Ki, Kd=Kd, **ps, Ms_ideal=ms_id,
                         Ms=ms, noise=ng, stable=st, IAE_pb=iae, IAE_fair=bi,
                         ratio=iae / bi, fair_gains=[float(v) for v in bk]))
        print(f"{name:4s} os {ps['overshoot']:6.2f}% ts {ps['ts']:6.3f} ITSE {ps['ITSE']:.4f} "
              f"| Ms ideal {ms_id:.2f} Ms {ms:.2f} noise {ng:5.2f} stable {st} IAE {iae:.4f} "
              f"| fair DE IAE {bi:.4f} ratio {iae / bi:.2f} gains {np.round(bk, 4)}", flush=True)
    # rules for reference
    for r in pb.STD_RULES:
        Kp, Ki, Kd = pb.RULES[r][1](pl)
        iae, ms, ng, _ = pb.evaluate(pl, Kp, Ki, Kd)
        print(f"rule {r}: gains {Kp:.4f} {Ki:.4f} {Kd:.4f} IAE {iae:.4f} Ms {ms:.2f} noise {ng:.2f}")
        rows.append(dict(name=r, rule=True, Kp=Kp, Ki=Ki, Kd=Kd, IAE_pb=iae, Ms=ms, noise=ng))
    json.dump(rows, open("rep_avr.json", "w"), indent=1)


if __name__ == "__main__":
    main()
