"""Experiment 53, part 1: the model's own answers, written before any program ran on these problems.

The person: "so we use ai like you to simulate it, not a computer. as you are aware of your capabilities in
pattern and simualtion. give it a shot at physics problems". The test: the language model that writes this
file answers 33 questions about the virtual wave computer of experiment 52 by reasoning alone (no code was
run on these problems, with these numbers, before this file was committed); then guess_run.py computes each
answer with the wave computer's parts and scores them. This file is not edited after its commit.

Lengths are in wavelengths. A coupler of angle t between two channels is [[cos t, i sin t], [i sin t, cos t]].
A "brick" layer is experiment 52's: a delay on every channel, then a coupler on every pair of neighbours,
pairs (0,1), (2,3), ... in layers 0, 2, 4, ... and pairs (1,2), (3,4), ... in layers 1, 3, 5, ...

Four kinds of question, and what I expect of myself (fixed here, before the run):
  A  a rule exists (a textbook formula):                    I expect 7 or more right of 8
  B  a pattern or a trend exists (statistics, scaling):     8 or more right of 13
  C  small sums done by hand, step by step:                 2 of 2
  D  only the sums give it (devices drawn by dice, deep):   at chance: 3 or fewer right of 10

Each line: id, the question, my answer, and the range inside which my answer counts as right.
How I got each answer is in HOW. Three answers lean on figures seen in experiment 52 (B10, B11, B12/B13).
"""
PRED = [
 # ---- A: a rule exists ----
 ('A1', 'two slits 50 apart, each 10 wide, a screen 30,000 away: how far apart are the dark lines nearest the middle', 600.0, 594.0, 606.0),
 ('A2', 'one slit 20 wide, a screen 30,000 away: how far from the middle is the first dark line', 1502.0, 1487.0, 1517.0),
 ('A3', 'a cell of two perfect 50/50 couplers with a delay of 1.0 radian between them on the top arm, light into the top: share of the light leaving at the top', 0.2298, 0.2288, 0.2308),
 ('A4', 'the same cell with both couplers off by 0.1 radian: share of the light leaving at the top', 0.2602, 0.2592, 0.2612),
 ('A5a', 'the search among 4,096 channels: share of the light on the marked channel after 50 passes', 0.99995, 0.999, 1.0),
 ('A5b', 'the same search after 25 passes', 0.5115, 0.5095, 0.5135),
 ('A5c', 'the same search after 100 passes (twice too many)', 0.0000007, 0.0, 0.001),
 ('A6', 'a lens of focal length 2,000 behind an opening 200 wide, a screen at the focus: how far from the middle is the first dark line', 10.0, 9.5, 10.5),
 # ---- B: a pattern or a trend exists ----
 ('B1', 'a random delay on each of 4,096 equally lit channels, then a lens: share of the channels brighter than twice the average (percent)', 13.5, 12.0, 15.0),
 ('B2', 'the same: share of the channels dimmer than half the average (percent)', 39.3, 36.8, 41.8),
 ('B3', 'the same: the brightest channel, in times the average', 8.9, 6.3, 11.5),
 ('B4', 'a grating of period 40, open half of each period, lit evenly: likeness (correlation of the light pattern) between the light 3,200 further on and the light at the grating', 0.90, 0.83, 0.97),
 ('B5', 'the same grating: likeness between the light 1,600 further on and the grating moved sideways by half a period', 0.92, 0.85, 0.98),
 ('B6', 'the same grating: likeness between the light 1,600 further on and the grating unmoved', -0.92, -0.98, -0.85),
 ('B7', '64 channels, light into channel 32, 40 brick layers, every coupler at angle 0.6, no delays: share of the light within 10 channels of channel 32', 0.25, 0.15, 0.40),
 ('B8', 'the same with a staircase of delays (pi/10 times the channel number, at every layer): share of the light within 10 channels of channel 32', 0.999, 0.95, 1.0),
 ('B9', 'the same staircase: which channel is the brightest after the 40 layers', 32, 32, 32),
 ('B10', 'meshes of 128 channels with every coupler off by 0.02 radians (drawn): likeness to the design, the mean of 5', 0.903, 0.893, 0.913),
 ('B11', 'the loop on a system of 16 unknowns of difficulty 300: round trips until it settles', 7200, 6700, 7700),
 ('B12', 'the stack of patterned layers with 2 masks, 30 rounds of training: unseen digits named right (percent)', 92.5, 89.0, 96.0),
 ('B13', 'the stack with 5 masks: unseen digits named right (percent)', 96.5, 94.5, 98.5),
 # ---- C: small sums by hand ----
 ('C1', '3 channels, light into channel 0: a coupler of angle 0.7 on (0,1), a delay of 1.3 on channel 1, a coupler of 0.4 on (1,2), a coupler of 1.1 on (0,1): the three shares of the light', (0.3019, 0.6352, 0.0629), 0.002, None),
 ('C2', '8 channels, light into channel 0, 6 brick layers, every coupler at 0.6, no delays: the brightest channel and its share', (2, 0.63), 0.02, None),
 # ---- D: only the sums give it ----
 ('D1', 'a lossless device of 16 channels drawn by dice (seed 53001), light into channel 0: the brightest output', 3, 3, 3),
 ('D2', 'the same, seed 53002', 11, 11, 11),
 ('D3', 'the same, seed 53003', 6, 6, 6),
 ('D4', 'the same, seed 53004', 14, 14, 14),
 ('D5', 'the same, seed 53005', 9, 9, 9),
 ('D6', '8 channels, 30 brick layers with every coupler angle and delay drawn by dice (seed 53006), light into channel 0: the brightest output', 4, 4, 4),
 ('D7', 'the same, seed 53007', 1, 1, 1),
 ('D8', 'the same, seed 53008', 6, 6, 6),
 ('D9', 'the same, seed 53009', 2, 2, 2),
 ('D10', 'the same, seed 53010', 5, 5, 5),
]
HOW = {
 'A1': 'dark lines where the two paths differ by half a wave: spacing = wavelength x distance / slit spacing = 30,000 / 50',
 'A2': 'first dark line of one slit at sine = wavelength / width = 0.05: 30,000 x tan(asin 0.05)',
 'A3': 'two-path interference: sin^2(delay / 2) = sin^2(0.5)',
 'A4': 'c^4 + s^4 - 2 c^2 s^2 cos(delay) with c^2 = (1 - sin 0.2) / 2, worked by hand',
 'A5a': 'sin^2((2 x passes + 1) x asin(1/64))', 'A5b': 'the same formula', 'A5c': 'the same formula: the light has left again',
 'A6': 'first dark line of a focus at wavelength x focal length / opening = 2,000 / 200',
 'B1': 'speckle: brightness follows the exponential law, so e^-2', 'B2': 'the same law: 1 - e^-0.5',
 'B3': 'the largest of 4,096 draws from that law: ln 4,096 + 0.577',
 'B4': 'the Talbot effect: a grating shows its own picture again at 2 x period^2 / wavelength; the fine detail (waves at steep angles) arrives out of step, estimated by hand from the first ten harmonics',
 'B5': 'at half that distance the picture is moved by half a period', 'B6': 'so it is the opposite of the unmoved grating',
 'B7': 'the light spreads at up to sin(0.6) channels a layer; the share of slow waves (under 10 channels in 40 layers) worked out from the lattice rule',
 'B8': 'a staircase of delays makes the light swing back and forth instead of spreading (Bloch oscillation); the swing here is under 4 channels',
 'B9': 'the swing takes 2 pi / (pi/10) = 20 layers, so after 40 the light is back where it entered',
 'B10': 'trend of experiment 52: 1 - likeness doubled with the size (0.0061, 0.0127, 0.0257, 0.0494)',
 'B11': 'trips = (ln 1e-13 + ln difficulty) / ln(1 - 1/difficulty), which fitted experiment 52',
 'B12': 'between 1 mask (78 to 82%) and 3 masks (95 to 97%) of experiment 52', 'B13': 'a little above 3 masks, near the ordinary learners',
 'C1': 'four steps of complex arithmetic by hand, six digits', 'C2': 'six layers by hand, three digits',
 'D': 'no rule and too many sums for the head: guesses',
}
