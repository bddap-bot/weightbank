# Routing into a shared weight bank against smaller plain models

Loss is cross-entropy on the validation split in nats per byte (divide by 0.693 for bits).

Two experiments are reported together. The first trained every configuration for 8,000 steps
at one learning rate (1e-3), three seeds. The second asks which of the first's gaps belong to
the designs and which to a short or mis-tuned comparison: every configuration gets a learning
rate chosen for it by sweeps, then three seeds at four times the budget (32,000 steps). The
second also adds configurations, trained at both budgets: two other routers for the model
with both banks routed, the fixed module-to-chunk map with no router at 1 and 2 chunks beside
the first experiment's 4 and 8, and the plain models they are compared with.
A gap is a configuration's mean validation loss minus the better of the two plain curves read
at its stored weights; negative means the configuration beats a plain model of its size.

## How a run ends

A run ends after a fixed number of optimizer steps, 8,000, 32,000 or 128,000, set before it starts.
Nothing watches the validation loss: no run stops early for having learned enough, and none
is trained until its loss stops falling. The one exception is a run whose logged training loss
stops being a finite number, which is ended and recorded as lost. The learning rate climbs for 200 steps and then follows a cosine toward a tenth of
its peak. The loss reported for a run is the validation
loss of the weights as they stand after the last step, over complete validation windows; no
earlier or best checkpoint is kept.

No run here is converged. The table sets each cell stopped at 8,000 steps (seed 0, the best
of the three rates tried) beside the same cell stopped at 32,000 (seed 0), and gives how far
the logged loss moved over the last 2,000 and the last 500 steps of the long run, averaged
over its three seeds. Four times the steps bought 0.064 to 0.089 at
every cell. Over the last 2,000 steps of the long run, by which point the rate is within a
tenth of its floor, the loss still falls by 0.002 to 0.004; over the last 500 it moves by
less than 0.001 in either direction. The curve is flat at the last step because the
schedule has brought the rate to its floor there, not because the model has stopped
learning: a longer run would end lower. Every comparison in this report is therefore
between runs of equal steps, and none is between converged models. Whether the order of
the model that picks per token and the fixed map survives four times the steps again is an
open hypothesis in the ledger (`picking-too-few-steps`).

| cell | in plain words | seed 0, stopped at 8,000 steps, best of 3 rates | seed 0, stopped at 32,000 steps | what 4 times the steps bought | change over the last 2,000 of 32,000 steps, mean of seeds | change over the last 500 of 32,000 steps, mean of seeds |
|---|---|---|---|---|---|---|
| `attn-c1-modern` | attention shared, fixed map, 1 chunk, modern architecture | 1.0640 | 0.9922 | -0.0718 | -0.0026 | -0.0003 |
| `attn-c2-modern` | attention shared, fixed map, 2 chunks, modern architecture | 1.0447 | 0.9814 | -0.0633 | -0.0022 | +0.0000 |
| `attn-c3-l12-modern` | attention shared, fixed map, 3 chunks, 12 modules, modern architecture | 1.0223 | 0.9588 | -0.0635 | -0.0035 | -0.0006 |
| `attn-l16-modern` | attention shared, fixed map, 4 chunks, 16 modules, modern architecture | 1.0066 | 0.9442 | -0.0624 | -0.0032 | +0.0005 |
| `both-c12-l16-modern` | attention and feed-forward shared, fixed map, 12 chunks, 16 modules, modern architecture | 1.0193 | 0.9491 | -0.0702 | -0.0033 | -0.0005 |
| `both-c6-modern` | attention and feed-forward shared, fixed map, 6 chunks, modern architecture | 1.0549 | 0.9859 | -0.0690 | -0.0028 | -0.0002 |
| `both-c9-l12-modern` | attention and feed-forward shared, fixed map, 9 chunks, 12 modules, modern architecture | 1.0307 | 0.9621 | -0.0686 | -0.0030 | +0.0002 |
| `both-modern` | attention and feed-forward shared, fixed map, 4 chunks, modern architecture | 1.0626 | 0.9989 | -0.0637 | -0.0032 | +0.0001 |
| `l16-modern` | nothing shared, 16 modules, modern architecture | 1.0199 | 0.9507 | -0.0692 | -0.0018 | +0.0000 |
| `modern` | nothing shared, modern architecture | 1.0575 | 0.9835 | -0.0740 | -0.0020 | +0.0001 |
| `plain-l4-modern` | nothing shared, 4 modules, modern architecture | 1.1128 | 1.0414 | -0.0714 | -0.0019 | +0.0001 |
| `plain-w184-modern` | nothing shared, width 184, modern architecture | 1.0820 | 1.0104 | -0.0716 | -0.0025 | -0.0003 |
| `plain-w224-modern` | nothing shared, width 224, modern architecture | 1.0684 | 0.9937 | -0.0747 | -0.0016 | -0.0001 |
| `full` | nothing shared | 1.0538 | 0.9819 | -0.0719 | -0.0032 | -0.0003 |
| `both` | attention and feed-forward shared, fixed map, 4 chunks | 1.0802 | 1.0122 | -0.0681 | -0.0040 | -0.0009 |
| `both-routed` | attention and feed-forward shared, picked per token, 4 chunks | 1.1208 | 1.0316 | -0.0892 | -0.0036 | +0.0004 |

![Validation loss along training](curves.png)

The curves are the four modern cells the reading leads with, logged every 500 steps on the
first 2,048 validation windows, which read about 0.02 above the loss over the whole split.
The plain model at full width is the lowest from about step 2,000 on and the plain model of
four modules the highest from step 1,000 on. The shared model starts below the plain model
narrowed to width 184, runs 0.002 to 0.005 above it from about step 8,000 to step 18,500,
crosses back between steps 19,000 and 20,000 and ends 0.012 below it. All four are flat
over the last 500 steps.

## Reading

What there is to adopt. The design this repository can describe is: share the attention
weights across modules through a fixed map, keep every module's feed-forward weights its
own, and use no router. In the modern architecture at eight modules of width 256, two
attention chunks store 4,865,184 weights, 75.5% of the unshared model's 6,444,192, at the
unshared model's compute per token. At that compute three seeds do not separate it from the unshared model
(0.9814 against 0.9819), and at that storage it ends 0.013 below
the plain model narrowed to width 224 on average and below it at every seed, while doing
about 1.3 times the narrowed model's multiplications per token. So it is a way to store a quarter fewer weights,
not a way to compute less. What of it is prior art: each of its parts, in kind. Fixed sharing across
layers, the cyclic map, sharing attention alone and what it costs at equal compute, a small loss or none for
fewer weights, are each published (the section "Prior art"), at larger scales
than this one and in settings that do not all agree. This repository adds measurements of them in one small byte-level model, on
one dataset. At eight modules that is all it adds. Against the published cyclic sharing of
whole layers at stored weights 0.04% apart and equal compute, sharing attention alone ends
lower at two seeds and not at the third (round 20, below), and one attention chunk, which
stores 5.4% fewer weights, loses to the same whole chunks at every seed (round 21). So at
eight modules the design beats a narrowed model of its storage, is not separated from the
unshared model of its compute, and nothing in it is shown that others could not already
take from published work.

At sixteen modules there is more. Four attention chunks for sixteen modules of width 256
store 9,598,784 weights, 75.2% of the unshared model's 12,756,800, at the unshared model's
compute per token, and at 32,000 steps they reach 0.9443 nats per byte. That is below the
unshared model at every seed (0.9496; by 0.0065, 0.0028 and 0.0065, and on the held-out
loss by 0.0051, 0.0041 and 0.0062; round 25), and below twelve whole chunks cycled, the
published form at stored weights 0.04% apart and the same compute, at every seed on
validation loss (0.9489; by 0.0049, 0.0016 and 0.0074) and at two seeds of three on the
held-out loss (round 22). At 8,000 steps it is below the whole chunks at every seed on both
losses, by 0.014 to 0.015 (round 24). The whole chunks themselves sit level with the unshared model.

Does the project now have something others could not already take from published work? A
measurement, yes; a method, no. The method is the published one: every part of the design
can be taken from the sources in "Prior art", and a reader who shared attention alone on
their strength would have built this model. What those sources do not give, in what was
read, is two comparisons, both now held here at three seeds and reproducible from the run
files.

The first compares which weights to share at 32,000 steps. With stored weights 0.04% apart and compute equal,
sharing attention alone ends below cycling whole layers at twelve modules (7.2 million
stored weights; every seed, both losses; round 29) and at sixteen (9.6 million; every seed
on validation loss, two of three held out; round 22), and at eight modules (4.9 million) at
two seeds of three. The margin is 0.003 to 0.005 nats per byte, about a third to a half of
a percent of the loss, and does not grow steadily with depth. At sixteen modules the best seed-zero
validation rate among 0.001, 0.002 and 0.004 was 0.002 for both attention sharing
and cycling. Rounds 27 and 28 checked the full unshared model at 0.0005 and
cycling at 0.004 respectively. Neither improved on its earlier rate.

**At 128,000 steps neither method leads on both losses at equal storage on
the one common seed.** Rounds 34 and 35 compared three rates for twelve whole
layers cycled through sixteen modules (9,602,544 weights). At rates 0.001,
0.002 and 0.004, seed 0 reached validation losses of 0.92708, 0.92232 and
0.92820 and held-out losses of 0.92493, 0.91870 and 0.92450. Validation
therefore selects 0.002. At that rate four attention chunks (9,598,784
weights) did better on validation (0.92023) but worse held out (0.92017).
Attention's rate came from 32,000 steps. Neither neighboring rate has yet
been measured for attention at this length. The narrower unshared model's
earlier comparison was at eight modules and 32,000 steps.

The second comparison holds compute equal and gives each module its own weights or
shares just the attention weights. **Round 30's lead does not survive tuning the
unshared model's learning rate.** At 32,000 steps the shared model won every seed on
both losses, with a mean validation lead of 0.0053 (round 25). At 128,000 steps the
lead looked larger at the same rates (0.0093, round 30). But doubling the unshared
rate from 0.001 to 0.002 brought its mean validation loss down from 0.9300 to 0.9228.
The shared model at 0.002 reached 0.9207. The gap of 0.0021 is smaller than the
unshared model's seed standard deviation of 0.0031, and the unshared model wins
seed 1 on both losses (round 33). Sharing saves a quarter of the weights at this
depth. These runs establish no loss advantage at 128,000 steps.

There was no separate test of stronger regularisation. Tuning the rate alone already
removed the consistent lead that extra weight decay was meant to explain. Both
models used weight decay 0.1 and no dropout. Whether stronger regularisation
would put the unshared model ahead remains unknown.

What limits both: one width (256), one dataset of 90 million bytes, models of 5 to 13
million weights, three seeds, differences under one percent of the loss, and one source
whose abstract names attention sharing and whole-layer sharing against parameter-matched
unshared baselines, without saying the attention is shared across layers, that could not be
read in full in two attempts, so "not published" is a statement about the reading. Whether
a shared model ending below the unshared model of its compute is published for
attention-only sharing was not searched for; the nearest source read, Zhussip et al., finds
a cost at far larger scale. In compute the design saves nothing at any depth tried: it is a
way to store a quarter fewer weights (on the GPU, 37 MiB of weights against the unshared
model's 49 at sixteen modules, with training peaks within 2% of each other). What would
widen or undo the measurement is in the ledger as open hypotheses: the attention rate at
128,000 steps, the unshared model at twelve modules, a regularised unshared model, and a
larger width and text.

A map that training can reorder, started from the fixed map, adds nothing to it: it moved
at every seed and ended at the fixed map's loss (round 23, under "Fixed maps").

The pair to judge sharing by holds compute equal. In the modern architecture, eight modules
at width 256 that each own their weights store 6,444,192 weights and reach 0.9819 nats per
byte at 32,000 steps. The same eight modules sharing four chunks through the fixed map store
3,289,936, 51% as many, and reach 1.0012. The two multiply by the same number of weights
per token, so the difference is what halving the stored weights costs at equal compute:
0.019 on average, and 0.015, 0.022 and 0.021 at the three seeds, where each model's seeds
have a standard deviation of 0.002 to 0.003. Sharing is not free. It is the cheapest of the
three ways tried here of storing half the weights: against the same full model, dropping to
four modules costs 0.058 and narrowing all eight to width 184 costs 0.031, and those two
also do about half the arithmetic per token, which sharing does not save. On the GPU the
shared model holds 13 MiB of weights against the full model's 25, and that is nearly all
it saves: a batch of 256 windows peaks at 508 MiB for one and 507 for the other, and a
training step at 1,879 and 1,916, where the 37 MiB between them are the gradient and
optimizer copies of the weights the shared model does not have (the table under "GPU
memory").

No per-token pick over both banks tried here beats the fixed map. Seven have been trained
over the same two banks at 32,000 steps, and each ends above the mod map's 1.0134 at every
seed: learned from the first step 1.0321, by a key per chunk 1.0321, without sampling noise
1.0459, with the router stopped after a quarter of training 1.0336, freed from the mod map
after a quarter 1.0320, leaning on the mod map by a fixed bonus 1.0346, and pushed back
onto the mod map by a rule 1.0618. Rounds 12 to 14, the last three, looked for an
assignment nearer the mod map's that lowers the pick's loss and found none; none of them
isolates the assignment. The freed pick starts from the mod map and keeps most of it (its
feed-forward picks are the mod map's, and 5 to 7 of 8 attention modules still pick their
mod-map chunk most often) and ends level with the pick learned from the start. The leaning
pick sits about 20 points nearer the map in one bank and 11 in the other and ends no
lower, at another learning rate. The pushed pick has the mod-map chunk as the most common
pick of 6 to 8 of 8 modules and ends 0.030 worse than the free pick; its bonuses ended in
the hundreds, which they reach only while a module stays short of the rule's share, so
that run is a rule and its routers pulling against each other and not a pick at ease over
a good assignment. Three assignments this far apart (the free or stopped pick, the leaning
one, the freed one) end within 0.003 of one another, 0.019 to 0.021 above the map. That is
what a cost of mixing chunks token by token as such would look like, and it is not proof
of one: each of the three differs from the free pick in something besides its assignment
(a handover, a learning rate, a rule), and in the freed runs only the attention picks left
the map, which points at the attention bank without a control. Rounds 15 and 16 supplied that control,
one bank at a time.

Both banks pay for picking per token, and the attention bank pays between five and six
times as much. With only the feed-forward bank shared, the mod map reaches 1.0044 and the per-token
pick 1.0090: the pick is above at every seed, by 0.0057, 0.0044 and 0.0037. With only the
attention bank shared, the mod map reaches 0.9877 and the pick 1.0137: above at every
seed, by 0.0237, 0.0244 and 0.0299. The two costs come to 0.031 together, more than the
0.019 the pick costs over both banks at once, so they do not add. The per-token pick, the
idea this project started from, is a negative result here: over both banks, over the
feed-forward bank alone and over the attention bank alone, at 32,000 steps on this data,
every pick trained ends above the fixed map over the same bank at every seed. No design
tried beats the fixed map over both banks at its stored weights: every per-token pick, the
bank fitted halfway loses to it, a low-rank correction on one chunk loses to the fixed map
of its stored weights, and of the other fixed maps the best only ties it (a map drawn at
random in the modern architecture, 1.0011 against 1.0012). A limit on the single-bank
comparisons: the two per-token cells chose rate 0.002, the highest they were run at, and
their fixed maps chose 0.002 with 0.004 also run. Why attention pays more is not shown;
one reading is that each token writes its key and value under its own chunk while queries
read them under another, and no run separates that from the router's cost in training. Left
untested: more steps (`picking-too-few-steps`, open in the ledger; its comparison at
128,000 steps is larger than a round), the modern architecture and other data.

The second track, fitting a bank to a trained model, got its first cell inside this
setup in round 17 and lost as well. Every module trained on weights of its own for half of
the steps; each chunk was then fitted to the modules the mod map gives it, with hidden
units and heads matched before the mean, and the shared model trained for the other half.
It ends at 1.0220 against the mod map's 1.0134 from scratch, above at every seed. The loss
right after the fit says why: about 1.10 just before it and 3.21 to 3.36 just after, so
a fit made from the weights alone lost most of what the unshared half had learned.

Most of what fixed sharing buys over a narrower plain model appears to come from the
attention bank. Read
against the plain curve at equal stored weights, the mod map over the feed-forward bank
alone is on the curve (0.0003 below), over the attention bank alone it is 0.0055 below at
four chunks and 0.0075 below at two, and over both banks at four chunks 0.0080 below; the four are read
at four different stored weights, one cell each.
Round 18 put the two-chunk attention cell beside plain cells that store what it stores:
0.9913 at 4,936,448 weights against 0.9980 for width 224 (1.5% more weights) and 1.0019
for six modules (512 fewer), lower at every seed against the first by 0.0049, 0.0102 and
0.0050. Stored weights are equal there and compute is not: the shared model does the
arithmetic of the full-width model, about 1.3 times the width-224 model's per token, and
against the unshared model of its own compute (0.9833) it gives up 0.0080 for 24% fewer
weights.

Round 19 ran the same pair in the modern architecture, and the gain measured there is
larger (the two pairs also differ in the learning rates chosen, so the architecture is not
isolated as the cause). Eight
modern modules sharing two attention chunks reach 0.9814 (0.9814, 0.9814, 0.9813) at
4,865,184 stored weights; the plain modern model narrowed to width 224 reaches 0.9946
(0.9937, 0.9950, 0.9952) at 4,952,368, 1.8% more. The shared model is lower at every seed,
by 0.0123, 0.0136 and 0.0139. Both cells also recorded the held-out loss, on 5 MB that
selected nothing: shared minus plain is -0.0163, -0.0173 and -0.0127 there. Compute is not
equal in that pair: the shared model does about 1.3 times the narrowed model's
multiplications per token. The pair that holds compute equal sets it against the unshared
modern model of eight modules at width 256, which reaches 0.9819 (0.9835, 0.9827, 0.9794)
at 6,444,192 weights. The shared model stores 24.5% fewer and ends 0.0005 lower on average,
lower at two seeds and higher at one, so three seeds do not separate the two: in the modern
architecture they show no cost of dropping three quarters of the attention weights, and
could not have shown one much under the unshared model's seed range of 0.004, where the
classic pair shows a cost at every seed, 0.008 on average. Neither cell of the modern pair
was run at a rate below the one it chose at the long budget. On the GPU the shared model
holds 19 MiB of weights against the unshared model's 25; a batch of 256 windows and a
training step peak within 1% of the unshared model's (the table under "GPU memory").

Round 20 set that design against the published form of fixed sharing at its own size:
eight modern modules cycling through six whole chunks, attention and feed-forward
together, which store 4,867,064 weights, 0.04% more, and compute the same. They reach
0.9847 (0.9859, 0.9872, 0.9811) against the attention-only model's 0.9814 (0.9814, 0.9814,
0.9813). Attention-only sharing is lower at two seeds, by 0.0045 and 0.0058, and 0.0002
higher at the third, and on the held-out loss the same two seeds are below and the same one above
(-0.0048, -0.0040, +0.0018). The seeds disagree, so the hypothesis stays open: the average difference, 0.0034,
is about the six-chunk model's own seed spread. This round does not show that which
weights are shared matters at equal stored weights. On validation loss the attention-only
model's seeds lie far closer together (within 0.0002, against 0.006); on the held-out loss
they do not (within 0.002, against 0.005), so that is not a finding either.

Round 21 took attention-only sharing to one chunk for all eight modules, 4,602,016 stored
weights, and it lost. It reaches 0.9932 (0.9922, 0.9923, 0.9951): above the six whole
chunks, which store 5.8% more, at every seed, by 0.0063, 0.0051 and 0.0140, and above the
unshared model of its compute at every seed, by 0.0113 on average, for 28.6% fewer stored
weights. Against two attention chunks the last chunk saved 5.4% of the stored weights and
cost 0.0118. So at three seeds, on this data and at this size, storing attention once
costs loss, where two chunks for eight modules were not separated from the unshared model.
The one-chunk cell chose the higher of the two rates it ran at the long budget. It is still
no worse than narrowing: the plain model narrowed to width 224 stores 7.6% more than the
one-chunk model and ends 0.0014 above it on average, 0.0001 to 0.0027 by seed, while
computing less.

Round 22 ran the pair of round 20 at twice the depth: sixteen modern modules that share
four attention chunks through the mod map and own their feed-forward weights, against
sixteen modules cycling through twelve whole chunks. They store 9,598,784 and 9,602,544
weights, 0.04% apart and 75.2% of the unshared sixteen-module model's 12,756,800, and
compute the same per token. Attention-only sharing reaches 0.9443 (0.9442, 0.9455, 0.9432)
and the whole chunks 0.9489 (0.9491, 0.9471, 0.9506): attention-only is lower at every
seed, by 0.0049, 0.0016 and 0.0074, a mean margin of 0.0046 against seed spreads of 0.0012
and 0.0018, so by the ledger's rule
`sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules` is supported. On
the held-out loss, which both cells carry, it is lower at two seeds and higher at one
(-0.0037, +0.0019, -0.0071): at seed 1 the whole chunks' held-out loss is their best,
0.9422 against 0.9441. Statuses are computed on validation loss, as for every earlier
cell, so the status stands, and a reader who weighs the two losses equally has five of six
differences on one side. What the round does not show: the rate sweeps of the two cells
stopped at different places under the one rule. The attention-only cell ran its long
budget at 0.001, 0.002 and 0.004 on seed 0 (0.9443, 0.9442, 0.9519); the whole-chunk cell
ran 0.001 and 0.002 (0.9521, 0.9491) and so ended at the highest rate it ran, with 0.004
untried for it. The unshared sixteen-module model has no runs, so what the dropped quarter
of the weights costs at this depth is not measured. And it is one depth: at eight modules
the same split left the seeds in disagreement. Each of these is in the ledger as an open
hypothesis: the pair at 8,000 steps, the unshared model at sixteen modules, the pair at
twelve modules, and the whole-chunk cell at rate 0.004. Both cells trained inside the
card's memory, 3,691 and 3,713 MiB at their peak in training (the table under "GPU
memory").

Round 24 took the first of those: the same two cells at 8,000 steps, a quarter of the
budget, both at the first-budget rate of 0.001. Attention-only sharing reaches 1.0069
(1.0066, 1.0077, 1.0063) and the whole chunks 1.0214 (1.0207, 1.0225, 1.0211):
attention-only is lower at every seed, by 0.0141, 0.0148 and 0.0148, and on the held-out
loss by 0.0135, 0.0149 and 0.0138, so
`sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-and-8000-steps` is
supported with the two losses in agreement. On validation loss the difference is three
times the one at 32,000 steps; the two budgets trained at different rates, 0.001 and 0.002,
so how much of the narrowing is the longer training and how much the rate is not separated. At
seed 0 the whole-chunk cell did better at rate 0.002 than at 0.001 at this budget (1.0193);
the attention-only cell at its best short rate is 0.0127 below that run too.

Round 25 trained the unshared model the two sixteen-module cells are cut down from:
sixteen modern modules at width 256 that each own their weights, 12,756,800 stored, the
compute of both. It reaches 0.9496 (0.9507, 0.9483, 0.9497) at rate 0.001. The model
sharing four attention chunks, with 24.8% fewer stored weights, is below it at every seed,
by 0.0065, 0.0028 and 0.0065 on validation loss and by 0.0051, 0.0041 and 0.0062 on the
held-out loss, so `sharing-attention-alone-costs-loss-at-equal-compute-at-sixteen-modules`
is refuted: at this depth and budget the shared model is the better one outright, where at
eight modules three seeds did not separate the two. The twelve whole chunks sit level with
the unshared model (+0.0016, +0.0012 and -0.0009, unshared minus whole;
`cycling-whole-layers-costs-loss-at-equal-compute-at-sixteen-modules` is open). So at
sixteen modules both ways of sharing drop a quarter of the weights at no loss shown, and
sharing attention alone ends lower than the unshared model as well. What this does not
show is why. At 32,000 steps a run draws 524 million bytes from a training text of 90
million, about six times its length; a model with fewer free weights may be ahead because it fits the
training text less closely, which more data or a regulariser on the unshared model could
undo, and no cell here tests that. The unshared cell's long sweep ran 0.001 and 0.002 and
chose the lower, with 0.0005 untried at the long budget. Both doubts are in the ledger: the
pair at 128,000 steps, which the loop prices at 61.3 GPU-hours, and the unshared cell at rate
0.0005.

Round 27 ran the second of those doubts: the unshared sixteen-module cell at seed 0 and rate
0.0005. It ends at 0.9516 on validation loss and 0.9521 on the held-out loss, against 0.9507
and 0.9475 at rate 0.001: no lower on either, the validation difference of 0.0009 being
inside the cell's seed spread. At seed 0 the lower rate was no better, which is all a rate
sweep asks, so round 25 stands as read. One run at one seed closes that doubt and shows nothing more.

Round 28 ran the other rate doubt, the one under round 22: twelve whole chunks at seed 0 and
rate 0.004, the rate above the two its sweep ran. On validation loss, which every rate here
is chosen by, it ends at 0.9499 against 0.9491 at rate 0.002, so the whole-chunk arm keeps
its rate and round 22 stands as read. On the held-out loss the same run ends 0.0008 lower
(0.9453 against 0.9461), still above the attention-only model's seed 0 on both losses (0.9442
and 0.9424). Both differences are inside the whole-chunk cell's seed spread (0.0018 on validation loss,
0.0031 held out), so
one seed does not say which of the two rates is better, only that the higher one gives the
whole chunks no lead that would undo the comparison.

Round 29 ran the pair at a third depth, twelve modules: three attention chunks (7,231,984
stored weights) against nine whole chunks (7,234,804, 0.04% more), the same split as at
eight and sixteen modules, both at rate 0.002, the higher of the two rates each sweep ran
(0.004 is untried for either cell). Attention alone reaches 0.9585
(0.9588, 0.9573, 0.9594) and the whole chunks 0.9617 (0.9621, 0.9620, 0.9611): lower at
every seed, by 0.0033, 0.0047 and 0.0017 on validation loss and by 0.0017, 0.0031 and
0.0023 on the held-out loss, a mean margin of 0.0032 against seed spreads of 0.0011 and
0.0006, so the hypothesis is supported, and here the two losses agree at every seed. So
on validation loss sharing attention alone ends below cycling whole layers at twelve and at
sixteen modules, and at eight at two seeds of three; on the held-out loss, at every seed at
twelve and at two seeds of three at eight and at sixteen. The margin does not grow steadily with depth: on
average 0.0034 at eight modules, 0.0032 at twelve and 0.0046 at sixteen. No unshared
twelve-module model has runs, so whether either shared model matches the unshared one at
this depth is not measured.

Round 30 trained the shared and the unshared sixteen-module models for 128,000 steps, three
seeds each, at the rates their seeds ran at with 32,000 steps (0.002 and 0.001; a sweep at
this budget did not fit the round, so that these are the best rates here is assumed). What
each outcome would count as was written into the hypothesis before the first run. Four
attention chunks reach 0.9207 (0.9202, 0.9205, 0.9214) and the unshared model 0.9300
(0.9310, 0.9278, 0.9313): the shared model is lower at every seed, by 0.0108, 0.0073 and
0.0099 on validation loss and by 0.0137, 0.0082 and 0.0142 on the held-out loss, so the
hypothesis is supported and outcome (a), the gap closing, is ruled out: the mean gap went
from 0.0053 at 32,000 steps to 0.0093. Between (b), a lead that lasts, and (c), a
regularisation effect, the rule written beforehand gives (b) with a doubt. Each unshared
run ends below the same seed's 32,000-step run (0.9310, 0.9278, 0.9313 against 0.9507,
0.9483, 0.9497), which (b) asks for. But the curve test, the last value against the
lowest, was tripped by four of the six runs, the unshared model at every seed (0.0041,
0.0031 and 0.0065 above its lowest) and the shared model at one (0.0022, 0.0025, 0.0049),
so neither (b)'s still-falling curve nor (c)'s upturn in the unshared model alone is met.
That test turned out to read one noisy point: the curve's last eight values of a run span
0.003 to 0.005. Averaged over 8,000 steps, a reading made after the runs and so worth less
than the rule, the unshared model's curve over its last three such stretches goes 0.9437,
0.9417, 0.9434 at seed 0, 0.9413, 0.9386, 0.9386 at seed 1 and 0.9422, 0.9406, 0.9396 at
seed 2: up by 0.0017 at one seed, level at one and down by 0.0010 at one, while the shared
model's still falls at every seed (by 0.0017 to 0.0031 over its last stretch). Halfway through training the unshared model is
the lower one (0.977 against 0.993 on the curve over steps 64,000 to 72,000, averaged over seeds); the shared
model passes it near step 110,000. So the unshared model slows down first, its
validation loss rising a little at one seed of three, which is what a model that has begun to fit its training text more
closely than the shared one would also do, and the runs cannot tell that from a lead that
more data would leave standing.

Round 31 halved the unshared model's learning rate from 0.001 to 0.0005 at 128,000 steps.
At seed 0 its validation loss rose from 0.9310 to 0.9462 and its held-out loss from
0.9339 to 0.9506. The shared model reached 0.9202 on both. The lower rate lost the
single-seed comparison, so it got no further seeds. The rate hypothesis remained open.

Round 32 doubled the unshared rate to 0.002. At seed 0 the unshared model reached
0.9236 on validation and 0.9225 held out. It came closer to the shared model on both
losses and beat its own runs at 0.001 and 0.0005. The hypothesis that 0.001 was best
stays open under the ledger rule because the two rate comparisons disagree.
The smaller gap called for the other two seeds at 0.002.

Round 33 completed those two unshared runs and reused the three shared runs from
round 30. At 128,000 steps, with both rates at 0.002, the validation losses in seed
order were 0.9202, 0.9205 and 0.9214 for the shared model against 0.9236, 0.9194
and 0.9255 for the unshared model. Held out, the shared model reached 0.9202,
0.9201 and 0.9196 against 0.9225, 0.9172 and 0.9239.

The shared model wins seeds 0 and 2 and loses seed 1 on each loss. The equal-rate
comparison is open under the three-seed rule. Round 30 remains supported at its
original rates. The unshared model improved at every seed on both losses when
its rate doubled, so the apparent growth of the lead with training depended on
using the rate chosen at 32,000 steps.

Round 26 went back to the classic architecture: eight modules that all use one attention chunk,
4,673,280 stored weights, against the plain model of six modules, which stores 5.6% more
and computes three quarters as much. One chunk reaches 0.9999 (0.9990, 0.9998, 1.0008) and
six modules 1.0019 (1.0043, 1.0002, 1.0011): lower at every seed, by 0.0053, 0.0004 and
0.0003, and at two of the three by less than the seed spread, so
`one-attention-chunk-for-every-module-beats-a-shallower-model` stays open.

The fixed map is not new: sending module i to chunk i mod N is the cycle strategy of Takase
and Kiyono (2021, "Lessons on Parameter Sharing across Layers in Transformers",
arXiv:2104.06022), which stacks M layers with independent parameters and repeats them in
the same order, and which they present as relaxing the sharing of one layer's parameters
with all layers, as in Universal Transformers (Dehghani et al., arXiv:1807.03819). A
vendor's release page for a model of about 9 billion parameters, SenseNova Loop-9B,
describes reuse across layers at that scale, in a layout with ends of its own: by the
vendor's account it stores 32 decoder layers and computes 56, running the middle 24 twice
with the same weights and the first four and last four once. No number of theirs is checked here. A map with ends of its own is
in the ledger as a refuted hypothesis (`own-ends-beat-the-all-shared-map`). The section
"Prior art" lists every source read and what of this repository's findings each one already
shows.

Three findings of the first experiment held in sign and shrank in size: attention routed
stays above the plain curve (+0.026 at the first budget, +0.021 at the long one), both routed
stays above it (+0.030, now +0.012), and the fixed map with no router stays below it (-0.015,
now -0.008) and still beats both routed on the same banks, by 0.019 where it was 0.045. One
moved: feed-forward routed went from -0.003, inside the seed spread, to +0.005 with all three
seeds above the curve (+0.003 to +0.008), so at the long budget it is slightly worse than a
plain model of its size and no longer level with it; part of that is the plain curve, since
at tuned rates the narrowed plain model became the better curve, and against the curve of
fewer modules, the better one at the first budget, feed-forward routed sits at -0.001. The
signs of those three held at both budgets and under tuned rates in this setup, where no run is trained to
convergence and the two other routers tried (no sampling noise, a key per chunk) did not
help, while both routed lost three fifths of its
gap, the fixed map half and attention routed a fifth to the longer budget and tuned rates:
choosing a chunk per token, over both banks or over attention, costs loss against a plain model and against fixed sharing of the
same weights, and fixed sharing is the only arrangement here that beats a plain model of
equal storage.

The loop described below has since run fourteen rounds at the long budget; the cells they
tried are the stars and other filled shapes on the chart. Rounds 12 to 14 are the three
picks laid over the mod map, read in the paragraph above this history. The fourth is the equal-compute pair above. Rounds 5
to 8 trained four fixed maps drawn at random beside the mod map, in the modern architecture
at equal stored weights: two are worse than the mod map at every seed, by 0.020 and 0.011,
and two are level with it (0.002 above and 0.0001 below on average), so at the mod map's
learning rate which module uses which chunk matters, by more than the training seed does,
and no drawn map is separated from the mod map on the better side (the section "Fixed maps"
has each map). Round 9 froze each module to its router's most common pick after a
quarter of training: 1.0683 against the mod map's 1.0134 and the routed model's 1.0321.
The frozen maps use only two or three of the four chunks (the section "Freezing the
picks"). Round 10 stopped the router after a quarter of training instead and let every
module go on picking per token: 1.0336, 0.0015 above the routed model and inside its own
seed spread, so what the router learns after the first quarter makes no measurable
difference to the pick's 0.019 over the mod map. Of the three rival explanations one is
supported by its rule, one refuted and one left open with its comparison finished (the
section "Stopping the router"). Round 11 gave the
first and the last module chunks of their own and cycled the six modules between them
through the other two chunks, at the same stored weights: 1.0157 against the mod map's
1.0012, worse at every seed. A low-rank correction per module on one shared chunk does
not beat a second chunk at equal stored weights. Rounds 2 and 3 took the fixed map, eight
modules reusing four chunks with no router, into a modern transformer (rotary positions,
root-mean-square norms, a gated feed-forward) and set it against two plain models. The
shared model reaches 1.0012. Four modules that own the same four chunks reach 1.0403, which
is 0.039 above. The stronger control keeps all eight modules and is narrowed: at width 184
it reaches 1.0133, so the shared model is 0.012 below it on average and below it at every
seed, by 0.012, 0.010 and 0.015, where each model's seeds have a standard deviation of
0.003.

How equal stored weights was reached: with one width, not exactly. A width has to be a
multiple of 8, so that each of the four heads has an even number of dimensions to rotate in
pairs. Width 184 stores 2.1% more weights than the shared model and width 176 would store
6.4% fewer, so the control is the nearer of the two and the larger model. If a modern plain
model gains from width as the classic ones do, the margin at exactly equal stored weights is
a little above 0.012: on the classic narrower curve 2.1% of stored weights is worth 0.002.
No second modern width has been run to show that. In the classic architecture the shared
model of the same shape is 0.008 below the narrower plain curve at equal stored weights. So
the gain did not shrink in the modern design: 0.012 over a larger plain model, against 0.008
at equal stored weights in the classic one. One comparison in each architecture does not say
by how much the two gains differ.

That is the result nearest to something to adopt: in this small byte-level transformer with
the modern parts, a model limited by stored weights reaches a lower loss as eight modules
sharing four chunks than as either plain model of that storage that was run, four modules at
full width or eight modules narrowed. Round 2's 0.039 was measured against the weaker of the
two controls. The modern plain model of four modules reads 0.008 worse than the same cell in
the classic architecture, while the modern shared model and the modern narrowed model read
better than their classic counterparts, by 0.012 and 0.008 (the table under "The modern
cells beside the classic architecture"). Of the three modern plain cells run, then, one reads
worse than its classic counterpart, one reads better, against an interpolated classic curve
and not a run of its own width, and the full model reads level with it (0.001 lower, inside
its seed spread), so the plain model reading worse is not general to modern plain models
here. No run isolates why the cell of four modules reads
worse, and no cause is claimed. Against the control that does not read worse the margin is
0.012, under a third of 0.039.

What this does not show. It is one dataset of bytes, one size (3.3 million stored weights),
one bank size (four chunks for eight modules), one training budget and three seeds. The
modern plain control is one width and one depth: it is 2.1% larger than the shared model
instead of an interpolation between two widths, and no other mix of depth and width at that
storage, such as six narrower modules, has been run in the modern architecture. Learning
rates are chosen on seed 0, and the narrowed model's two best rates end 0.0003 apart in
loss. Against these two controls stored weights are held nearly equal and compute is not: the
shared model runs eight modules at width 256, which multiply by about 1.9 times the weights
per token of eight modules at width 184 and twice those of four modules at width 256; the
pair at the head of this reading is the one that holds compute equal and lets storage
differ. On this GPU a training step of the
shared model and of the narrowed one took the same time, about 110 ms. Whether a per-token
pick fares differently in the modern architecture has not been run.

![Validation loss against stored weights](chart.png)

The chart is the long budget, whole on the left and enlarged between 3 and 7 million stored
weights on the right. The dark line is the plain model narrowed from width 256 to 96 at 8
modules; the lighter line is the plain model cut from 8 modules to 1 at width 256. Bands and
bars run from the lowest to the highest of three seeds. The dashed line joins the fixed
module-to-chunk map with no router at 1, 2, 4 and 8 chunks. The fixed map at 4 chunks and the
three models with both banks routed store the same weights to within 1.2%; their four points
are drawn side by side so that none hides another, which the chart notes under its panels.
Points are means of three seeds. A star is a cell with three seeds at this budget beyond
those of the first two experiments, tried by the loop described next; it is drawn just
right of its stored weights so that it hides no point of equal size. The two lines and the
other points are the classic architecture; the four small stars are the maps drawn at
random, set just left of the shared modern model they are compared with, and the large stars of the modern architecture are
read against one another, not against the lines: at about 3.3 million stored weights the
shared model lowest, the plain model narrowed to width 184 above it and the plain model of
four modules highest, with the map with own ends just above the narrowed model, and at 6.4
million the plain model of eight modules at full width, below them all. The legend label of every point and
star is spelled from the plain words the ledger gives each axis value: what the cell
shares, the values it has off the default, and for a cell that shares weights also how a
module gets its chunk and how many chunks a bank holds. A line's label opens with the same
words for what its cells have in common.

## Prior art

This section rests on 25 sources read in full text (24 papers and one informal report), four
read as abstract only, and six found by search but not read. After round 22 a second search
looked for one thing, a comparison of attention-only sharing with whole-layer sharing at
equal stored weights and at depth: it went back to four of the sources below (ALBERT,
Subformer, Cao et al., Zhussip et al.), and added one source, read as abstract only; what
it found is the last row of the table. After round 26 a second attempt was made to read that
source in full, without success; its entry below says what was tried. The second search also opened three sources listed below as
abstract only or not read, for that one question; they stay where they are listed. Numbers were taken from each
paper's HTML full text, and a source listed as "abstract only" or "not read" was not read
further. Five of the full texts were read in their main body but not to the end of their
appendices; they are marked "(read in part)". None of the sources trains a byte-level model, and
only one, a speech recogniser, has models under ten million weights. Where the table below says "found no source", that is a
statement about this reading, not proof of novelty.

### Read in full text

- Lan, Chen, Goodman, Gimpel, Sharma, Soricut (2019), "ALBERT: A Lite BERT for Self-supervised
  Learning of Language Representations", arXiv 1909.11942. Masked-LM encoder, 12 layers,
  12-108M weights; depth and width held equal. Table 4, average score at E=768: all-shared 79.8
  (31M), shared-attention 81.6 (83M), shared-FFN 79.5 (57M), not-shared 82.3 (108M); at E=128:
  80.1, 81.7 (64M), 80.2, 81.6 (89M). No equal-storage plain model.
- Dehghani, Gouws, Vinyals, Uszkoreit, Kaiser (2018), "Universal Transformers", arXiv
  1807.03819. Encoder-decoder; one block tied across depth, optional per-position halting.
  WMT14 En-De BLEU 28.9 against 28.0 for a Transformer stated to have the same parameter count
  (how matched is not given). The input-dependent part chooses the number of steps, never the
  weights.
- Takase, Kiyono (2021), "Lessons on Parameter Sharing across Layers in Transformers", arXiv
  2104.06022. Translation, speech, WikiText-103 decoder LM; whole layers; equal parameters, speed
  reported. LM test perplexity at 121M: plain 6-layer 21.13, all-shared 23.84, sequence 19.69,
  cycle 19.69, cycle(rev) 20.24. No consistent winner among the three maps across tasks.
- Reid, Marrese-Taylor, Matsuo (2021), "Subformer: Exploring Weight Sharing for Parameter
  Efficiency in Generative Transformers", arXiv 2101.00234. Encoder-decoder translation. BLEU:
  all-shared 14.3 (24M); all-shared with independent FFN 22.4 (27M); every-2-shared 27.2 and
  sandwich 27.3 (both 38M); unshared base 27.7 (61M). All-shared widened to 768 scores 22.0
  at 41M: the whole-layer form with half again the stored weights of the form that keeps
  each layer's feed-forward (27M) still ends below it. Storage is not equal, the depth of
  those rows is not stated, and it is translation. Sharing schemes are not compared on its
  language model.
- Xiao, Li, Zhu, Yu, Liu (2019), "Sharing Attention Weights for Fast Transformer", arXiv
  1906.11024. Translation decoder. What is shared is the computed attention distribution, reused
  by upper layers, not the parameter matrices; a speed method. Average BLEU 27.37 to 27.31 with
  32% faster decoding. The sharing pattern is learned once for the model, not per token.
- Dabre, Fujita (2018), "Recurrent Stacking of Layers for Compact Neural Machine Translation
  Models", arXiv 1807.05353. Translation; one layer reused six times. BLEU on Tr-En: 17.31
  against 13.75 for the one-layer model of equal storage and 18.36 for the unshared six-layer
  model holding 3.26 times the weights. The equal-storage model is shallower, not narrower.
- Liu, Zhao, Iandola, Lai, Tian, Fedorov, Xiong, Chang, Shi, Krishnamoorthi, Lai, Chandra
  (2024), "MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases",
  arXiv 2402.14905. Decoder LMs, 125M and 350M; whole blocks; equal storage, depth doubled.
  Average accuracy: no sharing 44.6 / 49.6, adjacent 45.0 / 50.2, repeat-all-over (cyclic)
  45.2 / 50.7, reverse 44.8 / 50.1.
- Pires, Lopes, Assogba, Setiawan (2023), "One Wide Feedforward is All You Need", arXiv
  2309.01826. Translation, 228M, equal depth and width. Baseline 35.6 BLEU; FFN shared across
  encoder and decoder 34.5 (136M); decoder self-attention shared 26.5 (207M); encoder
  self-attention shared 35.5 (207M). It concludes the FFN is redundant and layer-specific
  attention is not.
- Bae, Fisch, Harutyunyan, Ji, Kim, Schuster (2024), "Relaxed Recursive Transformers: Effective
  Parameter Sharing with Layer-wise LoRA", arXiv 2410.20672. Pretrained decoder LMs converted to
  cyclic tied layers, then trained on. Gemma accuracy by initialisation: stepwise 51.7, average
  46.7, random 37.6; full model 60.1. Rank-64 LoRA on stepwise: 51.8. No comparison against more
  tied blocks at equal storage.
- Lin, Wang, Zhang, Wang, Xiao, Zhu (2023), "Understanding Parameter Sharing in Transformers",
  arXiv 2306.09380. Translation, FLOPs reported. At equal parameters sharing lifts BLEU 27.56 to
  28.27 at about twice the FLOPs; a retuned unshared model reaches 28.62 at the original FLOPs,
  and the paper attributes the gain largely to better convergence.
  Reusing a layer four or six times falls below the unshared model of equal storage.
- Saunshi, Dikkala, Li, Kumar, Reddi (2025), "Reasoning with Latent Thoughts: On the Power of
  Looped Transformers", arXiv 2502.17416 (read in part). Decoder LM, 1B, depth 24. Perplexity,
  plain against looped, for 12, 8, 6, 4 unique layers: 8.16 / 7.90, 8.75 / 8.19, 9.25 / 8.42,
  10.12 / 8.79; unshared 24-layer 7.40. First and last blocks untied: 7.81.
- Schwethelm, Rückert, Kaissis (2026), "How Much Is One Recurrence Worth? Iso-Depth Scaling Laws
  for Looped Language Models", arXiv 2604.21106 (read in part). Decoder LMs, 30-98M, untied
  two-layer ends. At equal FLOPs looped models trail the untied one by 0.03-0.06 nats (two
  passes) to 0.09-0.12 (eight). A fitted exponent of 0.46 values one reuse at under one unique
  block.
- Bae, Kim, Bayat, Kim, Ha, Schuster, Fisch, Harutyunyan, Ji, Courville, Yun (2025),
  "Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level
  Computation", arXiv 2507.10524 (read in part). Decoder LMs from scratch. At equal FLOPs:
  unshared 2.7824 nats (315M), two passes 2.8079 (167M), four 2.8781 (98M). The map with unique
  first and last layers is reported best. Its router picks depth per token, not weights.
- David Hay, Wolf (2024), "Dynamic Layer Tying for Parameter-Efficient Transformers", arXiv
  2401.12819. Decoder LM from scratch; a learned tying pattern, one for the whole model, changing
  during training. WikiText-2 perplexity: learned 49.37, untied 53.57, fixed cycle 51.93,
  cycle(rev) 52.83, sequence 54.01, permuted layer indices 65.21, shallow model of equal storage
  54.64.
- Gong, Lv, Guan, Yan, Wu, Zhang, Huang, Zhao, Yan (2024), "Mixture-of-Modules: Reinventing
  Transformers as Dynamic Assemblies of Modules", arXiv 2407.06677. GPT-2-sized decoders;
  per-token routers over banks of attention and feed-forward modules. Validation loss 2.72
  against 2.81 at equal parameters and about twice the compute; from scratch 2.85 against 2.81.
  No fixed assembly of the same bank is run.
- Csordás, Irie, Schmidhuber, Potts, Manning (2024), "MoEUT: Mixture-of-Experts Universal
  Transformers", arXiv 2405.16039. Decoder LMs, 44M-1B, parameter-matched. Perplexity 18.30
  against 18.97 at 44M and 10.90 against 11.15 at 1B. A group of two layers repeated is best,
  one fully shared layer worse, and AABB stacking nearly as poor as no grouping (figure only).
- Wang, Li (2023), "ResidualTransformer: Residual Low-Rank Learning with Weight-Sharing for
  Transformer Layers", arXiv 2310.02489. Speech recognition, 18 layers. Word error rate: six
  shared sets 13.81, three 14.59, one 17.26; unshared 13.28. With a rank-16 residual plus a diagonal per layer:
  three sets 14.12 (12.2M) against four plain sets 14.28 (12.6M); two sets 14.62 (9.0M) against
  three plain 14.59 (9.5M).
- Nouriborji, Rohanian, Kouchaki, Clifton (2022), "MiniALBERT: Model Distillation via
  Parameter-Efficient Recursive Transformers", arXiv 2210.06425. Masked-LM encoder; a one-layer
  recursive student distilled from BERT, not built from its weights. GLUE average 78.63 (31M),
  79.70 with per-recursion adapters (32M); BERT-base 83.81 (110M). No equal-storage comparison
  against a second shared layer.
- Verma, Murray, Duh (2025), "Merging Feed-Forward Sublayers for Compressed Transformers", arXiv
  2501.06126. Pretrained GPT-2 Large; feed-forward units matched across layers, averaged, tied,
  then fine-tuned. Perplexity 16.16 to 17.27 with a third tied, 18.66 with half, 21.31 with 35 of
  36. Attention is not merged; no figure before fine-tuning; no tied-from-scratch baseline.
- Cao, Yang, Zhao (2024), "Head-wise Shareable Attention for Large Language Models", arXiv
  2402.11819. Pretrained Llama2; attention heads in later layers take the weights of similar
  earlier heads, without or with post-training. Benchmark average 43.71, then 41.60 with 10% of
  heads shared and 37.39 with 30%. Attention only; not from scratch.
- Zhussip, Shopkhoev, Ali, Lefkimmiatis (2025), "Share Your Attention: Transformer Weight Sharing
  via Matrix-based Dictionary Learning", arXiv 2508.04581 (read in part). Decoder LMs from
  scratch, 110M-729M, equal depth and width. Attention shared cyclically, about 17% fewer total
  weights by its parameter counts: WikiText perplexity 76.11 to 78.97, 44.49 to 47.63, 30.88 to
  32.27. No feed-forward arm.
- Jaggi (2026), "Tying the Loop -- Tied Expert Layers in Mixture-of-Experts Language Models",
  arXiv 2606.16825 (read in part). Mixture-of-experts decoder LMs, untied ends. Validation loss:
  untied 3.432 (488M), experts tied 3.469 (186M), experts and attention tied 3.512 (161M). Tied
  and widened to equal storage: perplexity 21.95 against 22.62. No attention-only arm.
- Mikaelyan, Imani, Salvaris, Pathak, Fayyaz (2025), "DeltaLLM: Compress LLMs with Low-Rank
  Deltas between Shared Weights", arXiv 2501.18596. Pretrained Phi-3.5 and Llama-3.2; later
  blocks reuse an earlier block's MLP weights plus a trained low-rank delta. Average 0.66 to 0.59
  at 12% fewer weights. Compared with layer dropping, not with more shared blocks.
- Zhang, Peng, Wu, Liu, Xiao, Fu, Yuan (2022), "MiniViT: Compressing Vision Transformers with
  Weight Multiplexing", arXiv 2204.07154. Vision. Swin-T top-1: unshared 81.2 (28M), plain
  sharing 79.0 (12M), with per-layer transformations 79.2, with distillation 79.8, both 81.4.
  No attention-only against MLP-only arm.
- Informal, not peer reviewed: Yozh, Diskin, Borzunov (2022), "Parameter sharing revisited
  again", a Weights & Biases report. Decoder LMs; width 2048 with three shared sets against
  narrower unshared models of equal storage. In words only (its curves are charts): adjacent
  sharing lost to the baseline, cyclic beat adjacent, randomised weight-level sharing trailed the
  best layer-wise maps.

### Read as abstract only

- Mu and eleven co-authors (2024), "Cross-layer Attention Sharing for Pre-trained Large Language
  Models", arXiv 2408.01890: what it shares across layers of pretrained models is the computed
  attention weights; sharing them directly, without rearranging the attention heads, is ineffective.
- Muchane, Sokolik, Goldblum, Lotfi (2026), "Leveraging Low-Rank Structure for Effective
  Weight-Sharing in Language Models", a paper at an ICLR 2026 workshop, found after round 22 in
  a search for comparisons of attention-only against whole-layer sharing at depth. A second
  attempt to read it in full, after round 26, failed: the one site that hosts it serves the
  full text only behind a browser check, and no preprint, mirror, archived copy, code
  repository or author page holding it was found. Its abstract, read in that site's open
  listing, says: weights are shared across attention heads and across transformer layers, with
  low-rank modules for their differences; pretraining runs compare several sharing strategies
  under strict parameter-matched constraints at four scales from 100M to 1B parameters;
  attention matrices, and even entire layers, can be shared without degrading performance,
  while overly aggressive sharing gives diminishing or negative returns; and, where sharing is
  effective, it trades more compute per parameter for less memory, matching or improving on
  parameter-matched unshared baselines. So the baselines the abstract names are unshared
  models of equal stored weights. It does not say whether the attention matrices are shared
  across heads, across layers or both, so whether the paper sets attention shared across
  layers against whole layers shared, at equal stored weights, and at which depths, cannot be
  told from it. It is still the source most likely to hold
  such a comparison and has to be read before the sixteen-module comparison is called
  unpublished.
- Wang and eight co-authors (2026), "SMELT: Scaling Laws for Compute-Matched MoE Looped
  Transformers", arXiv 2609.01343: parameter-matched comparisons of looped models mix the gain
  with extra compute; looping the middle layers still helps with compute and parameters matched.
- Kirsch (2026), "LSTM-Style Looped Transformers with Shared KV Caches", arXiv 2610.33360: 40.4%
  fewer weights at nearly equal forward compute, the loss cost of tying smallest at low token
  budgets.

### Not read

- "Basis Sharing: Cross-Layer Parameter Sharing for Large Language Model Compression", arXiv
  2410.03765.
- "Sparse Universal Transformer", arXiv 2310.07096.
- "Speeding up Deep Model Training by Sharing Weights and Then Unsharing", arXiv 2110.03848.
- "CR-Net: Scaling Parameter-Efficient Training with Cross-Layer Low-Rank Structure", arXiv
  2509.18993.
- "ShishuLM", arXiv 2510.13860.
- "CHASE: Cache-Hole-Adapted Skip Exit for Looped State-Space Language Models", arXiv 2607.10110.
- Topics not searched to a source: deep equilibrium models, parameter-allocation networks, soft
  sharing over template banks. One search for cross-layer sharing ablations on enwik8 or other
  byte-level models returned none.

### What of this repository's findings is published

| Finding | Status | Nearest sources and what differs |
|---|---|---|
| Fixed sharing across modules beats a plain model of equal stored weights (compute not equal) | Published, widely | Takase & Kiyono (21.13 to 19.69 perplexity), MobileLLM, Saunshi et al., Dabre & Fujita, Universal Transformers, MoEUT, Dynamic Layer Tying. In nearly all, the equal-storage plain model is shallower at the same width, not narrower at the same depth; only the informal report (mixed, no numbers) and Jaggi (mixture of experts) use a narrower one. Lin et al. attribute the gain largely to better convergence and match it without the extra compute. |
| With whole chunks shared in the classic architecture, the gain grows as chunks get fewer (4, 2, 1) | Partly published, evidence conflicting | Same direction against a shallower plain model: Saunshi et al. (gain 0.26, 0.56, 0.83, 1.33 perplexity for 12, 8, 6, 4 unique layers, computed here from its table). Opposite: Lin et al., Takase & Kiyono, Subformer and MoEUT all find one fully shared layer worse than a few. The 4, 2, 1 trend against a narrower plain model: found no source. |
| Most of the gain appears to come from sharing attention; sharing feed-forward alone shows none | Partly published, sources disagree by setting | Agrees: ALBERT (the drop comes from sharing the FFN), in a masked-LM encoder at equal depth and width with no equal-storage plain model; weakly Subformer. Disagrees: Pires et al. (shared decoder self-attention costs 9 BLEU), DeltaLLM, Verma et al., which share or merge the feed-forward part. The split in an autoregressive model at equal storage: found no source. |
| A per-token pick among shared chunks loses to the fixed map | Found no source for the comparison | Mixture-of-Modules routes per token over attention and feed-forward banks but runs no fixed map over the same bank. Dynamic Layer Tying learns one pattern for the whole model and reports it ahead of fixed cycle (49.37 against 51.93). Universal Transformers and Mixture-of-Recursions choose depth, not weights; MoEUT has no unrouted shared baseline. |
| The cyclic map beats some maps drawn at random; own first and last chunks do not help | Partly published | Cyclic ahead of adjacent or reversed maps: MobileLLM, MoEUT, Dynamic Layer Tying, the informal report; no winner in Takase & Kiyono. No clean test against random layer maps was found; the nearest is a permuted-index ablation in Dynamic Layer Tying. Subformer shows no clear help from own first and last layers (27.3 against 27.2 BLEU); Saunshi et al. (7.81 against 7.90) and Mixture-of-Recursions report that they do, at far larger scale. |
| One chunk with a low-rank correction per module loses to two chunks at equal stored weights | Partly published; the nearest source finds otherwise | The mechanism is published (ResidualTransformer, Relaxed Recursive Transformers, DeltaLLM, MiniALBERT). The only equal-storage test read, ResidualTransformer in speech with rank 16 plus a diagonal, has the low-rank form ahead or level (14.12 against 14.28; 14.62 against 14.59 word error rate). This finding's direction in a language model: found no source. |
| Fitting a bank to a trained unshared model by matching and averaging weights loses most of what was learned | Partly published, mostly with the opposite outcome | Relaxed Recursive Transformers: averaging without matching is its weakest pretrained start (46.7 against 51.7) yet ends well above tying from scratch (37.6) after further training. Verma et al.: matching, averaging and tying feed-forward sublayers recovers with fine-tuning. Neither merges attention or gives the loss straight after conversion; none finds conversion ending below from-scratch sharing. |
| At equal compute, sharing attention alone stores about a quarter fewer weights for a small loss (classic) or none measured (modern) | Published in kind, not at this scale or unit | ALBERT: 23-28% fewer weights for -0.7 or +0.1 average score, in a masked-LM encoder. Zhussip et al.: decoder LMs from scratch, about 17% fewer weights for roughly 0.04-0.07 nats per token, computed here from its perplexities. Whole-layer costs at equal compute: Saunshi et al., Schwethelm et al., Mixture-of-Recursions. |
| At sixteen modules, sharing attention alone ends below cycling whole layers at equal stored weights and equal compute (validation loss, three seeds; two seeds of three held out) | Found no source for the comparison; one candidate unread | A second search after round 22 looked for attention-only against whole-layer sharing with storage held equal, at one depth or several. Every table read of models trained from scratch that holds both arms reports stored weights without equalising them: ALBERT (83M against 31M, a masked-LM encoder at twelve layers) and Subformer (27M against 24M, and against 41M for the widened whole-layer model; translation). Zhussip et al. run attention-only sharing at 12 and 24 layers with no whole-layer arm; ALBERT's depth sweep and Takase & Kiyono, MobileLLM and Dynamic Layer Tying have the whole-layer arm alone. In a pretrained model, Cao et al. set head-wise attention sharing against a layer-wise baseline at the same sharing ratio; what that baseline ties was not established. No source read measures which sublayer is cheaper to share as depth grows. The abstract of Muchane et al. names attention sharing and whole-layer sharing against parameter-matched unshared baselines, without saying the attention is shared across layers; two attempts to read it in full failed. |

## The design space and the loop

This section is generated from [ledger.json](ledger.json), the record of the design space:
its axes, every cell tried with the run files behind it, the hypotheses, and each round the
loop has run. The sections after it write up the two experiments that came before the loop. A cell is one value
on every axis. A cell's name is the tags of its values that differ from the default, in the
order of the axes, and `full` when none does; the training budget is the directory the run
file sits in. Learning rate and seed are not axes.

### Axes

| axis | meaning | values (default in bold) | tags in a run's path |
|---|---|---|---|
| shared | which weights the modules draw from a bank instead of owning: none, feed-forward, attention or both | **none**, ff, attn, both | `ff`, `attn`, `both` |
| pick | how a module gets its chunk: fixed is module i to chunk i mod N; ends gives the first module and the last a chunk of their own and cycles the modules between them through the rest; drawn is a map drawn at random before training and kept for the whole run (each module's chunk is drawn uniformly, and the modules are drawn again together until every chunk is used); routed is a per-token learned pick sampled with noise; argmax the same without noise; keys scores a learned key per chunk; frozen is routed until a quarter of training, then each module keeps its most common pick; stopped is routed with the router's weights held still after that quarter; freed is the mod map for a quarter of training, then a per-token pick whose score for the module's mod-map chunk carries a bonus of 6 that falls in a straight line to nothing by half of training, so the pick ends as the router alone; held is a per-token pick from the first step whose score for the module's mod-map chunk carries a constant bonus of 2, at evaluation too, which the router can outvote; kept is a per-token pick from the first step whose bonus toward the module's mod-map chunk is set by a rule instead of fixed: it starts at nothing and after every training step moves by a tenth of how far the share of the module's tokens whose top-scoring chunk is its mod-map chunk fell short of 60% (up) or was over it (down), never below nothing, so a module whose router votes away from the map is pushed back until 60% of its top picks are on it; the bonus each module ends with is used at evaluation; movable is the mod map at the first step with a score per module and chunk that training can change: every module computes with its highest-scoring chunk, whole and for every token, the scores start at 2 for the module's mod-map chunk and nothing for the others, and each score is trained by the slope of the loss along a small blend of the module's weights toward that chunk, so the map changes only when a module's score for another chunk overtakes its own, an exact tie going to the lower-numbered chunk; the scores take no weight decay and stay out of gradient clipping, so until the map first moves the model trains exactly as the mod-map model | **fixed**, ends, drawn, routed, argmax, keys, frozen, stopped, freed, held, kept, movable | `ends`, `drawn`, `routed`, `routed-argmax`, `routed-keys`, `frozen-picks`, `stopped-router`, `freed`, `held`, `kept`, `movable` |
| draw | which map a drawn pick uses: the seed of the generator the map is drawn from, apart from the training seed, so one draw is one map at every training seed; 0 with any other pick | **0**, 1, 2, 3, 4 | `d1`, `d2`, `d3`, `d4` |
| chunks | bank size: chunks stored per shared kind | 1, 2, 3, **4**, 6, 8, 9, 12 | `c1`, `c2`, `c3`, `c6`, `c8`, `c9`, `c12` |
| rank | rank of a low-rank correction each module adds to the shared chunk it uses; 0 is none | **0**, 24 | `r24` |
| modules | compute modules (layers) | 1, 2, 4, 6, **8**, 12, 16 | `plain-l1`, `plain-l2`, `plain-l4`, `plain-l6`, `l12`, `l16` |
| width | hidden width | 96, 128, 160, 184, 192, 224, **256** | `plain-w96`, `plain-w128`, `plain-w160`, `plain-w184`, `plain-w192`, `plain-w224` |
| steps | training budget in optimizer steps; the tag is the directory under runs/ | **8000**, 32000, 128000 | `8000`, `32000`, `128000` |
| architecture | the transformer around the banks: classic is learned positions, layer norms and a GELU feed-forward; modern is rotary positions, root-mean-square norms and a gated feed-forward | **classic**, modern | `modern` |
| start | how a fixed-map bank's training starts: scratch shares the chunks from the first step; fitted trains every module on weights of its own for the first half of the steps, then fits the bank to them and trains the shared model for the second half under the same rate schedule. The fit is from the weights alone: within each group of modules the mod map gives one chunk, the hidden units of every feed-forward step and the heads of every attention step are reordered to match the group's first module (the assignment with the largest summed inner product, a reordering that leaves what a module computes unchanged), and the chunk becomes the mean of the group, the least-squares fit of one chunk to it. The optimizer's running averages for a chunk carry on from the group's first module. The model evaluated, and the stored weights counted, are the shared model's; a run also records its validation loss right after the fit. It goes with the mod map only, with no correction | **scratch**, fitted | `fitted` |

Adding an axis or a value is one edit to the ledger's `axes`. Names, the cells a hypothesis
may name, the loop and the tables here follow from it; cells already tried sit at the new
axis's default. The model has to know the value: a cell naming one it cannot build is
refused. With nothing shared, `pick`, `chunks` and `rank` stay at their defaults.

### Hypotheses

A hypothesis lists the comparisons that would settle it. By default a comparison finishes
when each cell has finite losses at three seeds at its own rate. It favours the hypothesis
at three seeds when the lower cell is
below the higher one at every seed and the mean difference exceeds both cells' seed spread
(standard deviation), and goes against it when the lower cell is above by the same test. A
hypothesis is `supported` when all its comparisons are finished and favour it, `refuted`
when all go against it, and `open` otherwise; one with no comparison stays open and is
never picked. A lower priority number is run first. Priorities and hypotheses are edited by
hand in the ledger; statuses are computed.

| priority | hypothesis | statement | settling comparisons (lower minus higher, by seed) | status |
|---|---|---|---|---|
| 0 | the-whole-chunk-arm-keeps-rate-0.002-at-128000-steps | At sixteen modern modules and 128,000 steps, the plan screens twelve whole chunks cycled through the modules at seed zero at rates 0.001, 0.002 and 0.004. The three rates were tried at 32,000 steps, where 0.002 won validation loss; that does not establish its rate at this budget. Each screen is a separate comparison and completed runs are reused. Choose the lowest finite validation loss, breaking an exact tie toward the lower rate; held-out loss is reported but does not select the rate. Supported means neither neighboring rate improves validation at seed zero; open means one does or a screen is missing. These one-seed screens do not decide the attention-versus-whole-layer finding. Complete seeds one and two only at the selected rate, provided the remaining budget covers them. If the best screened rate is at an edge, record that the optimum is not bracketed; any further screen needs its deciding outcomes written first and must fit the remaining budget. Compare with round 30 attention runs at 0.002, reporting paired differences on both losses and the ledger status from validation. A lead requires every seed lower and a mean margin above both seed standard deviations; a reversal requires the opposite; otherwise it is open. Call attention ahead on both losses only when both satisfy that rule. If the tuned cycling comparison is open or refuted, do not run the narrowed control: no advantage beyond whole-layer cycling has been established. If it is supported on both losses, test the narrowed control next if the remaining budget permits. The attention rate was selected at 32,000 steps and has not been swept at 128,000; this comparator is conditional on that rate until its own screen fits the budget. A total limit of 60 GPU-hours includes interrupted runs; budget or memory exhaustion leaves the missing evidence explicit and is not a model result. | `128000/both-c12-l16-modern` at rate 0.002 below `128000/both-c12-l16-modern` at rate 0.001, seed 0 alone: -0.0048<br>`128000/both-c12-l16-modern` at rate 0.002 below `128000/both-c12-l16-modern` at rate 0.004, seed 0 alone: -0.0059 | **supported** |
| 0 | four-attention-chunks-keep-rate-0.002-at-128000-steps | At 128,000 steps, does 0.002 still give the lowest seed-zero validation loss for four attention chunks across sixteen modern modules? The shorter sweep and the split result against cycling in round 34 leave this uncertain. Compare 0.002 separately with 0.001 and 0.004. The hypothesis is supported if neither neighbor lowers validation loss and open otherwise or while incomplete. Beginning with round 35, allow 90 GPU-hours including interruptions to complete both rate screens and compare the selected rates. For each arm choose the lowest finite validation loss at seed zero, favoring the smaller rate on a tie. An edge winner leaves the optimum unbracketed. Keep held-out loss out of the choice. Reuse completed runs. For each loss a lead requires all three paired seeds in one direction and a mean margin above both sample standard deviations. Call attention ahead only if it leads on both losses, and cycling ahead only for the reverse. Otherwise the joint result is open. If the selected rates split the two losses at seed zero, neither arm can meet the joint rule and no further seeds are needed. Only a joint attention lead warrants a rate screen for the narrower unshared model if time remains. | `128000/attn-l16-modern` at rate 0.002 below `128000/attn-l16-modern` at rate 0.001, seed 0 alone: not run<br>`128000/attn-l16-modern` at rate 0.002 below `128000/attn-l16-modern` at rate 0.004, seed 0 alone: not run | **open** |
| 1 | a-per-token-pick-over-the-feed-forward-bank-alone-beats-the-fixed-map-over-it | With the feed-forward bank alone shared, where within the bank no token reads through another token's pick, a per-token pick reaches a lower loss than the mod map over the same bank at the same steps. Over both banks seven picks lost to the mod map; this is the untested place the freed pick's runs make most likely for a pick to hold its own. The per-token cell has its runs (1.0090 at 4,430,404 stored weights); the fixed-map cell with only the feed-forward bank shared has none and trains at the fixed map's pace. | `32000/ff-routed` below `32000/ff`: +0.0057, +0.0044, +0.0037 | **refuted** |
| 1 | a-per-token-pick-over-the-attention-bank-alone-loses-to-the-fixed-map | With the attention bank alone shared, the mod map reaches a lower loss than the per-token pick over the same bank at the same steps. One reading of why it would: each token writes its key and value under its own chunk and queries read them under another. The freed pick's runs point here (only its attention picks left the map) without a control. Placing the pick's cost in this bank takes this result together with the feed-forward one. The per-token cell has its runs (1.0137 at 5,480,004 stored weights); the fixed-map cell with only the attention bank shared has none. | `32000/attn` below `32000/attn-routed`: -0.0237, -0.0244, -0.0299 | **supported** |
| 1 | low-rank-correction | A shared bank plus a low-rank correction per module beats plain sharing at equal stored weights: one chunk per bank with a rank-24 correction in each of the 8 modules reaches a lower loss than the fixed map with two chunks, which stores 2,304 more weights (0.1%). | `32000/both-c1-r24` below `32000/both-c2`: +0.0094, +0.0081, +0.0023 | **refuted** |
| 1 | halving-stored-weights-costs-loss-at-equal-compute | At equal compute in the modern architecture, halving the stored weights costs loss: the plain model of eight modules at width 256, which owns all eight chunks of each kind, reaches a lower loss than eight modules sharing four chunks through the fixed map. The two multiply by the same number of weights per token; the shared model stores 3,289,936 weights, 51% of the plain model's 6,444,192. Supported means sharing has a price at equal compute, and the differences are its size; refuted would mean the shared model reaches the lower loss with half the weights; open, that three seeds do not separate the two. | `32000/modern` below `32000/both-modern`: -0.0154, -0.0217, -0.0209 | **supported** |
| 1 | a-pick-freed-from-the-fixed-map-beats-the-fixed-map | A per-token pick laid over a good assignment beats that assignment: the freed pick, which starts as the mod map and is let go once the chunks have specialised, reaches a lower loss than the mod map over the same two banks at the same steps, its rate chosen by the same protocol. The freed model stores the routers on top of the banks, 1.0% more weights. A pick that never leaves the map is the mod map, so the report says how far the freed picks moved off it. | `32000/both-freed` below `32000/both`: +0.0189, +0.0143, +0.0226 | **refuted** |
| 1 | a-pick-freed-from-the-fixed-map-beats-a-pick-learned-from-the-start | A per-token pick that starts as the fixed map and is freed only once the chunks have specialised beats a pick learned from the first step. A chunk has to be something stable before choosing among chunks can mean anything. The pick value freed is that pick: every module computes through the mod map for the first quarter of training with the routers idle; from then on the routers pick per token, with a bonus of 6 on the score of the module's mod-map chunk (under 1% of sampled picks leave the map at that moment) that falls in a straight line to nothing by half of training. The second half trains the router alone, and that is the model evaluated. A model whose picks never leave the mod map is the mod map, which already ends below the pick learned from the start, so the comparison counts only with the share of picks off the map the report gives beside it. | `32000/both-freed` below `32000/both-routed`: -0.0005, -0.0057, +0.0059 | **open** |
| 1 | compress-a-trained-model | A trained unshared model can be compressed into a shared bank and keep a lower loss than the same shared model trained from scratch. The start value fitted is the first cell that expresses it: every module trains on weights of its own for half of the steps, each chunk of the bank is then fitted to the modules the mod map gives it (hidden units and heads matched, then the mean), and the shared model trains for the other half. It ends as the model of the fixed map: the same stored weights, the same steps and the same rate protocol, so the comparison is against the mod map trained from scratch (1.0134). The second track's fit to a published model already found layers trained apart with almost nothing in common even with units matched, so the likelier outcome is refuted; each run records its loss right after the fit, which says whether what the unshared half learned was lost in the fit or the shared half was too short to recover it. Supported would mean a bank is better reached through an unshared model than trained shared from the start. | `32000/both-fitted` below `32000/both`: +0.0107, +0.0090, +0.0059 | **refuted** |
| 1 | sharing-attention-alone-beats-the-unshared-model-at-sixteen-modules-with-four-times-the-steps | Whether the shared model's lead over the unshared one at sixteen modules is an effect of the short budget: at 128,000 steps, four times the budget it was found at, sixteen modern modules sharing four attention chunks still reach a lower loss than the unshared sixteen-module model. At 32,000 steps a run draws about six times the length of the training text, so the fewer free weights of the shared model may help by fitting the training text less closely; with four times the steps that would show as the unshared model falling further behind, and a lead that came only from slower early progress of the unshared model would show as the gap closing. Supported would make the result one about what the models can reach, refuted or open one about a budget. How it runs: a rate sweep of its own at this budget would be eight runs at the least, which the loop prices at 61.3 GPU-hours and which come to 74 to 89 at the pace the sixteen-module runs of rounds 27 and 28 trained at (8,348 and 9,983 seconds for 32,000 steps), more than the round has. So the comparison names its rates: three seeds of each cell at the rate its three seeds ran at with 32,000 steps, 0.002 for the shared model (0.001 and 0.004 also ran there) and 0.001 for the unshared one (0.0005 and 0.002 also ran), six runs, seed by seed. That the best rate is the same with four times the steps is assumed, not measured. What each outcome would count as, written before the first run. Unshared minus shared at 32,000 steps was 0.0065, 0.0028 and 0.0065 on validation loss, 0.0053 on average. (a) The gap closes: the shared model is not lower at every seed by a mean margin above both seed spreads (status open or refuted). The lead at 32,000 steps is then not shown to last: it was the unshared model's slower early progress, or these rates do not suit this budget, which the comparison cannot tell apart; either way sharing attention stores a quarter fewer weights with no gain in loss shown at this budget. (b) The gap lasts: status supported, on the held-out loss the shared model also lower at every seed, and the unshared model's own validation curve still falling at its end: at every seed its last value is within 0.003 of its lowest, and its final validation loss is below the final loss of the same seed's 32,000-step run. The lead is then one that more training of the unshared model on this text does not remove. (c) A regularisation effect: status supported, with the unshared model's validation curve turning up before the end at two seeds or more (its lowest value more than 0.003 below its last, or its final validation loss above the final loss of the same seed's 32,000-step run) while the shared model's does not at any seed. The shared model then wins by fitting a small training text less closely, which more data or a regulariser on the unshared model could undo, and that is all the comparison shows. Anything else that is supported (the held-out loss disagreeing at a seed, one seed turning up, both models turning up) is read as (b) with the doubt said; a comparison abandoned because a run did not end with a finite loss decides nothing. The curve is an estimate from the first 2,048 validation windows, so it is compared only with itself. Runs record validation loss during training and no training loss, so overfitting is read from the validation curve alone. Round 30 ran it: the shared model lower at every seed, by 0.0108, 0.0073 and 0.0099 on validation loss and by 0.0137, 0.0082 and 0.0142 held out, so (a) is ruled out; by the rule above the outcome is (b) with a doubt, since the curve test was tripped by the unshared model at every seed and by the shared model at one. | `128000/attn-l16-modern` at rate 0.002 below `128000/l16-modern` at rate 0.001: -0.0108, -0.0073, -0.0099 | **supported** |
| 1 | the-unshared-sixteen-module-model-had-its-best-learning-rate | The unshared sixteen-module model was not run above its best rate. Its long sweep ran 0.001 and 0.002 on seed 0 (0.9507, 0.9534) and stopped, by the one rule every cell is swept by, at the lower of the two, with 0.0005 untried at the long budget. One run settles it: the unshared cell at seed 0, 32,000 steps and rate 0.0005, about 2 GPU-hours. A loss at or above 0.9507 leaves round 25 as it stands; one below 0.9442, the shared model's seed 0, would undo it at that seed; between the two, the shared model's lead is smaller than round 25 gives. Round 27 ran it: 0.9516 at rate 0.0005 against 0.9507 at 0.001, so round 25 stands. The comparison below names the two rates and the one seed, so the loop can pick it; supported means the untried rate was no better at that seed, and open that it was lower: completing that rate to three seeds is then an edit of the comparison, made only where a status could change. | `32000/l16-modern` at rate 0.001 below `32000/l16-modern` at rate 0.0005, seed 0 alone: -0.0009 | **supported** |
| 1 | the-whole-chunk-arm-at-sixteen-modules-had-its-best-learning-rate | The sixteen-module comparison is not an artefact of the rate sweep. The two arms were swept by one rule and it stopped at different places: the attention-only cell ran its long budget at rates 0.001, 0.002 and 0.004 (0.9443, 0.9442, 0.9519 on seed 0), the whole-chunk cell at 0.001 and 0.002 alone (0.9521, 0.9491), because its best rate at the long budget was also its best at the short one and led by less than 0.005. So the whole-chunk arm ended at the top of the rates it ran, with 0.004 untried. One run settles it: the whole-chunk cell at seed 0, 32,000 steps and rate 0.004, about 2.4 GPU-hours. A loss at or above 0.9491 leaves the comparison as it stands; a lower one means the whole-chunk arm was run below its best rate and the pair has to be read again at that rate with three seeds. Round 28 ran it: 0.9499 at rate 0.004 against 0.9491 at 0.002 on validation loss (0.9453 against 0.9461 held out), so the comparison stands as it was. The comparison below names the two rates and the one seed, so the loop can pick it; supported means the untried rate was no better at that seed, and open that it was lower: completing that rate to three seeds is then an edit of the comparison, made only where a status could change. | `32000/both-c12-l16-modern` at rate 0.002 below `32000/both-c12-l16-modern` at rate 0.004, seed 0 alone: -0.0008 | **supported** |
| 1 | a-map-training-can-reorder-from-the-mod-map-beats-the-mod-map | A map that starts as the mod map and can be reordered by training ends below the mod map kept fixed. Eight modern modules share two attention chunks and own their feed-forward weights, as in the design the report describes; the movable cell keeps a score per module and chunk, starts them so that the map is the mod map, and lets training move them. It stores exactly the fixed cell's 4,865,184 weights, since a trained map is eight chunk numbers, and trains at the fixed cell's learning rate. By construction it is the fixed model at the first step and trains exactly as the fixed model, bit for bit, until its map first moves (a test in the repository holds it to that); it is not prevented from ending worse once the map has moved, and no construction here is. What trains a score is a first-order signal, the slope of the loss along a small blend of the module's weights toward another chunk, not a measurement of what the swap would do. What earlier rounds tried of learned maps is different in kind: every router (routed, argmax, keys, stopped, freed, held, kept) picks a chunk per token, the last three leaning on the mod map while they do, and all lost to the fixed map; frozen turns a per-token router into one map after a quarter of training, a map learned from scratch rather than from the mod map; drawn maps are random and never trained. This is the first cell where one map for the whole model is learned starting from the mod map. Each run records every move of the map and, every 500 steps, how far each module's mod-map chunk leads its other chunk, so a map that never moved reads as exactly that, and a lead that never fell can be told from one that fell and recovered. Supported would mean that maps training moved ended lower at every seed; whether the map a run ended with is the better fixed map from the first step is a further comparison, not this one. Refuted would mean moving costs. Open with no moves would mean the scores never gathered enough against the mod map to overtake a lead of 2, which says as much about that lead as about the map. | `32000/attn-movable-c2-modern` below `32000/attn-c2-modern`: +0.0001, +0.0001, +0.0003 | **refuted** |
| 1 | sharing-attention-still-leads-at-the-best-unshared-rate-on-seed-zero | At 128,000 steps the sixteen-module model sharing four attention chunks still ends below the unshared model at the rate that won the unshared sweep on seed 0. Round 32 narrowed the validation gap to 0.0034 at rate 0.002. Two more unshared seeds at that rate complete the comparison with the shared runs from round 30. Supported means the lead survives on validation, with a qualification if any held-out seed disagrees. Open means the lead is no longer established and refuted means the unshared model wins. The original comparison at different rates retains its own status. | `128000/attn-l16-modern` at rate 0.002 below `128000/l16-modern` at rate 0.002: -0.0034, +0.0011, -0.0041 | **open** |
| 2 | reuse-survives-the-modern-architecture | The gain from reuse survives the modern architecture: with rotary positions, root-mean-square norms and a gated feed-forward, eight modules reusing four chunks still beat the plain model of four modules. | `32000/both-modern` below `32000/plain-l4-modern`: -0.0425, -0.0422, -0.0326 | **supported** |
| 2 | sharing-beats-a-narrowed-modern-model | In the modern architecture the shared model beats a plain model that keeps all eight modules and stores no fewer weights: eight modules reusing four chunks through the fixed map reach a lower loss than the plain model narrowed to width 184, the width nearest to the shared model's stored weights among multiples of 8, which stores 70,088 more weights (2.1%). | `32000/both-modern` below `32000/plain-w184-modern`: -0.0115, -0.0097, -0.0152 | **supported** |
| 2 | the-mod-map-beats-a-map-drawn-at-random | Which module uses which chunk matters: in the modern architecture the mod map, where every chunk serves two modules four apart, reaches a lower loss than a fixed map drawn at random over the same four chunks. A drawn map uses every chunk, so it stores exactly the mod map's weights, and it trains at the mod map's learning rate. One comparison per drawn map: supported means every drawn map is worse, refuted that every one is better, and open that the maps do not all fall on one side by more than the spread of training seeds. | `32000/both-modern` below `32000/both-drawn-d1-modern`: -0.0210, -0.0175, -0.0203<br>`32000/both-modern` below `32000/both-drawn-d2-modern`: -0.0135, -0.0099, -0.0104<br>`32000/both-modern` below `32000/both-drawn-d3-modern`: -0.0051, +0.0030, -0.0033<br>`32000/both-modern` below `32000/both-drawn-d4-modern`: -0.0015, +0.0030, -0.0011 | **open** |
| 2 | a-pick-held-to-an-even-assignment-closes-the-distance | A per-token pick loses to the mod map because its routers lean each module on too few chunks, not because mixing chunks token by token is worse as such: a per-token pick whose routers are kept leaning on the bank as evenly as the mod map spreads the modules ends below the free per-token pick. The pick value held is that pick: a per-token pick from the first step with a constant bonus of 2 on the score of the module's mod-map chunk (an untrained router then puts 71% of a module's picks on that chunk), kept at evaluation. The bonus is a standing lean and not a lock: the router can outvote it token by token, so the report gives how many modules' most common pick stayed the mod map's. Whether it reaches the mod map itself is the next hypothesis. A model whose picks never leave the mod map is the mod map, which already ends below the pick learned from the start, so the comparison counts only with the share of picks off the map the report gives beside it. The round that trained it found the bonus did not keep the routers there (the mod-map chunk stayed the most common pick of 3 or 4 of 8 modules), so this status speaks for a standing bonus of 2 and not for an assignment that is kept. | `32000/both-held` below `32000/both-routed`: +0.0008, +0.0036, +0.0030 | **refuted** |
| 2 | a-pick-held-to-an-even-assignment-beats-the-fixed-map | A per-token pick held near the mod map reaches a lower loss than the mod map over the same two banks at the same steps, its rate chosen by the same protocol. The round that trained it found the bonus did not keep the routers there (the mod-map chunk stayed the most common pick of 3 or 4 of 8 modules), so this status speaks for a standing bonus of 2 and not for an assignment that is kept. | `32000/both-held` below `32000/both`: +0.0202, +0.0236, +0.0197 | **refuted** |
| 2 | sharing-attention-alone-beats-a-narrowed-model | Sharing pays in the attention bank: eight modules of width 256 that share two attention chunks through the mod map and own their feed-forward weights reach a lower loss than the plain model of eight modules narrowed to width 224, which stores about 1.5% more. Read against the plain curve at equal stored weights, the fixed map over the attention bank alone (four chunks, 5,462,784 weights, 0.9877) is about 0.006 below it and the fixed map over the feed-forward bank alone (4,413,184 weights, 1.0044) is on it, so what fixed sharing buys over a narrower model appears to come from attention. This comparison takes the attention bank to half the chunks, where the stored weights meet a plain cell that has its runs. Supported would make it the design to offer: share attention, keep feed-forward, with no router. | `32000/attn-c2` below `32000/plain-w224`: -0.0049, -0.0102, -0.0050 | **supported** |
| 2 | sharing-attention-alone-survives-the-modern-architecture | The gain from sharing attention alone is not a property of the classic architecture: with rotary positions, root-mean-square norms and a gated feed-forward, eight modules of width 256 that share two attention chunks through the mod map and own their feed-forward weights reach a lower loss than the plain modern model narrowed to width 224, which stores about 1.8% more. In the classic architecture the pair is 0.9913 against 0.9980. Neither modern cell has runs. Supported would make sharing attention and keeping feed-forward the design to carry to a larger model and another dataset; refuted would leave it a finding about the classic setup here. | `32000/attn-c2-modern` below `32000/plain-w224-modern`: -0.0123, -0.0136, -0.0139 | **supported** |
| 2 | sharing-attention-alone-beats-sharing-whole-modules-at-equal-stored-weights | What sharing attention alone adds to published cyclic sharing: at equal stored weights and equal compute, eight modern modules that share two attention chunks and own their feed-forward weights reach a lower loss than eight modules that cycle through six whole chunks, attention and feed-forward together (the mod map over both banks at six chunks, modules seven and eight reusing the chunks of the first two). The two store 4,865,184 and 4,867,064 weights, 0.04% apart, and multiply by the same number of weights per token, so nothing but which weights are shared differs. Cycling whole layers is the published form of fixed sharing; no source read for the report compares it with attention-only sharing at equal stored weights in an autoregressive language model trained from scratch. Supported would make which weights to share a finding of this project; refuted or open would leave the design no better than the published one at its size. | `32000/attn-c2-modern` below `32000/both-c6-modern`: -0.0045, -0.0058, +0.0002 | **open** |
| 2 | one-attention-chunk-beats-six-whole-chunks-that-store-more | At two attention chunks against six whole chunks of equal stored weights the seeds disagreed: attention-only sharing was lower at two and 0.0002 higher at one. The claim to test puts attention-only sharing at a disadvantage in storage: eight modern modules that all use one attention chunk and own their feed-forward weights (4,602,016 stored weights) reach a lower loss than eight modules cycling through six whole chunks (4,867,064, 5.8% more), at the same compute per token. Supported would say that in this model, on this data and at three seeds, sharing attention alone used stored weights better than cycling whole modules; refuted or open would leave the design no better than the published one. | `32000/attn-c1-modern` below `32000/both-c6-modern`: +0.0063, +0.0051, +0.0140 | **refuted** |
| 2 | sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules | The pair whose seeds disagreed at eight modules, at twice the depth: sixteen modern modules that share four attention chunks through the mod map and own their feed-forward weights reach a lower loss than sixteen modules cycling through twelve whole chunks. The two store 9,598,784 and 9,602,544 weights, 0.04% apart, three quarters of the unshared sixteen-module model's 12,756,800, and compute the same per token. At eight modules attention-only sharing was lower at two seeds and 0.0002 higher at the third. Supported would be the first result here, at three seeds and one size, on something no source read for the report compares: which weights to share. Refuted would leave the design no better than cycling whole layers, and open, not shown better. Round 22 ran it: lower at every seed on validation loss, by 0.0049, 0.0016 and 0.0074, and on the held-out loss lower at two seeds and 0.0019 higher at the third. | `32000/attn-l16-modern` below `32000/both-c12-l16-modern`: -0.0049, -0.0016, -0.0074 | **supported** |
| 2 | sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-and-8000-steps | The sixteen-module result does not depend on the step count: at 8,000 steps, a quarter of the budget it was found at, sixteen modern modules sharing four attention chunks reach a lower loss than sixteen cycling through twelve whole chunks, at the same stored weights as at 32,000 steps (9,598,784 and 9,602,544). Both cells train at the first-budget rate of 0.001, as every 8,000-step cell does. Seed 0 of each exists from the long cells' short sweeps: 1.0066 against 1.0207 at rate 0.001 (the whole-chunk cell's best short rate was 0.002, where it reached 1.0193). Round 24 ran the four runs that remained. Refuted or open would mean the difference at 32,000 steps appears only late in training, or is the size of the seed spread. | `8000/attn-l16-modern` below `8000/both-c12-l16-modern`: -0.0141, -0.0148, -0.0148 | **supported** |
| 2 | sharing-attention-alone-costs-loss-at-equal-compute-at-sixteen-modules | What the dropped weights cost at depth: the unshared modern model of sixteen modules at width 256, which stores 12,756,800 weights and computes what the shared models compute, reaches a lower loss than sixteen modules sharing four attention chunks, which store 9,598,784, 24.8% fewer. At eight modules three seeds did not separate two attention chunks from the unshared model. Supported would put a price on the quarter of the weights attention-only sharing drops at sixteen modules; open, that none is shown, as at eight; refuted, that the shared model is the better one outright. Round 25 ran the unshared cell: it ended above the shared model at every seed, by 0.0065, 0.0028 and 0.0065, so this is refuted and the shared model is the better one at this depth and budget. | `32000/l16-modern` below `32000/attn-l16-modern`: +0.0065, +0.0028, +0.0065 | **refuted** |
| 2 | cycling-whole-layers-costs-loss-at-equal-compute-at-sixteen-modules | The published form of sharing against the unshared model at depth: the unshared modern model of sixteen modules (12,756,800 stored weights) reaches a lower loss than sixteen modules cycling through twelve whole chunks (9,602,544, 24.7% fewer), which compute the same. Both cells have their runs, so the status is computed from them. Supported would put a price on the quarter of the weights whole-layer cycling drops; open, that none is shown; refuted, that cycling whole layers is better outright, as sharing attention alone is at this depth. | `32000/l16-modern` below `32000/both-c12-l16-modern`: +0.0016, +0.0012, -0.0009 | **open** |
| 2 | sharing-attention-alone-beats-sharing-whole-modules-at-twelve-modules | A third depth between the two tried: twelve modern modules that share three attention chunks and own their feed-forward weights reach a lower loss than twelve cycling through nine whole chunks, the same split as at eight modules (two against six) and sixteen (four against twelve), at 7,231,984 and 7,234,804 stored weights, 0.04% apart. At eight modules the seeds disagreed and at sixteen attention-only sharing was lower at every seed; supported here would make it a trend with depth, and refuted or open would leave sixteen modules as the one size where it shows. Round 29 ran it: lower at every seed, by 0.0033, 0.0047 and 0.0017 on validation loss and by 0.0017, 0.0031 and 0.0023 on the held-out loss; the mean margin, 0.0032, is no larger than at eight modules (0.0034), so the comparison holds at twelve without a margin that grows steadily with depth. | `32000/attn-c3-l12-modern` below `32000/both-c9-l12-modern`: -0.0033, -0.0047, -0.0017 | **supported** |
| 2 | sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-with-four-times-the-steps | Whether which weights are shared still matters with four times the steps: at 128,000 steps sixteen modern modules sharing four attention chunks reach a lower loss than sixteen cycling through twelve whole chunks, at the stored weights of the 32,000-step pair (9,598,784 and 9,602,544). The attention-only cell has its three runs at rate 0.002 (round 30); the whole-chunk cell would run at 0.002, the rate its seeds ran at with 32,000 steps, with no sweep at this budget, three runs, about 38 GPU-hours at the pace of round 30's shared runs. Supported would carry the comparison of rounds 22 and 29 to the longer budget; open or refuted would leave it a finding about 32,000 steps and under. | `128000/attn-l16-modern` at rate 0.002 below `128000/both-c12-l16-modern` at rate 0.002: not run | **open** |
| 2 | the-unshared-sixteen-module-model-had-its-best-learning-rate-at-128000-steps | The unshared sixteen-module model was not held back by its rate at 128,000 steps. Round 30 ran it at 0.001, the rate chosen at 32,000 steps, with no sweep at the longer budget. Two runs settle it at seed 0, one at rate 0.0005 and one at 0.002, about 9 GPU-hours each: supported means neither ends below 0.9310, the cell's seed 0 at rate 0.001, and round 30 stands; a run below 0.9202, the shared model's seed 0, would undo round 30 at that seed, and one between the two would make the shared model's lead smaller than round 30 gives. The shared model's rate at this budget has the same doubt and is not priced here. | `128000/l16-modern` at rate 0.001 below `128000/l16-modern` at rate 0.0005, seed 0 alone: -0.0152<br>`128000/l16-modern` at rate 0.001 below `128000/l16-modern` at rate 0.002, seed 0 alone: +0.0074 | **open** |
| 3 | picking-lock-in | A per-input pick loses to the fixed map because routers lock in early, near-random picks: with each module frozen to its router's most common pick after a quarter of training, the model still loses to the fixed map of module i to chunk i mod N. | `32000/both` below `32000/both-frozen-picks`: -0.0472, -0.0627, -0.0547 | **supported** |
| 3 | picking-chase | A per-input pick loses because chunks and router chase each other: holding the router's weights still after a quarter of training beats letting it learn throughout. | `32000/both-stopped-router` below `32000/both-routed`: +0.0004, +0.0030, +0.0011 | **open** |
| 3 | picking-worse-function | A per-input pick loses because mixing chunks token by token is a worse function than one chunk per module, even under a router that no longer moves: frozen picks beat a stopped router. | `32000/both-frozen-picks` below `32000/both-stopped-router`: +0.0274, +0.0397, +0.0369 | **refuted** |
| 3 | a-pick-kept-on-the-fixed-map-beats-the-fixed-map | A per-token pick whose assignment is kept the mod map's by force beats the mod map: the kept pick, whose bonus toward each module's mod-map chunk rises until 60% of the module's top-scoring picks are on it and falls back when more are, reaches a lower loss than the mod map over the same two banks at the same steps, its rate chosen by the same protocol. It has no handover (the freed pick's loss rose at its handover) and the rule answers a router that votes away (the held pick's routers outvoted a fixed bonus). It stores the routed model's weights, 1.0% above the mod map, and one bonus per module per bank beside them. The comparison counts only if the report's table shows the mod-map chunk as the most common pick of every module and a share of picks off the map above nothing; the table also gives the bonus each module ended with. | `32000/both-kept` below `32000/both`: +0.0425, +0.0584, +0.0441 | **refuted** |
| 3 | a-pick-kept-on-the-fixed-map-beats-a-pick-learned-from-the-start | The per-token pick loses to the mod map because of the assignment its routers settle on, not because chunks are mixed token by token: the kept pick, which may mix chunks on up to 40% of a module's tokens over the mod map's assignment, ends below the free per-token pick. If it ends level with the free pick while the table shows every module's most common pick on the map and picks off it, the assignment is not what the 0.019 pays for. A win would not separate the mod map's assignment from any assignment that concentrates each module on one chunk; that would take the same rule over a drawn map. The round that trained it met the condition (every module's most common pick on the map) at one seed of three, and the kept pick ended worse than the free pick, not level. | `32000/both-kept` below `32000/both-routed`: +0.0231, +0.0384, +0.0274 | **refuted** |
| 3 | one-attention-chunk-for-every-module-beats-a-shallower-model | Attention can be shared all the way: eight modules of width 256 that all use one attention chunk and own their feed-forward weights reach a lower loss than the plain model of six modules, which stores about 6% more. Sharing the attention bank alone sits 0.0055 below the plain curve at four chunks and 0.0075 below at two; this asks whether the gain keeps growing to one chunk, where the stored attention weights are an eighth of the unshared model's. Supported would say attention needs storing once; refuted, that two chunks is about where the gain stops. | `32000/attn-c1` below `32000/plain-l6`: -0.0053, -0.0004, -0.0003 | **open** |
| 3 | one-attention-chunk-for-every-module-costs-loss-at-equal-compute-in-the-modern-architecture | Attention cannot be shared all the way for nothing: the unshared modern model of eight modules at width 256 reaches a lower loss than the same modules all using one attention chunk and owning their feed-forward weights, which store 4,602,016 weights, 28.6% fewer, at the same compute per token. At two attention chunks three seeds do not separate the shared model from the unshared one (0.9814 against 0.9819); this asks whether one chunk is where sharing attention starts to cost. Refuted would say one stored attention chunk was no worse than eight in this model; open, that three seeds show no cost. | `32000/modern` below `32000/attn-c1-modern`: -0.0087, -0.0096, -0.0157 | **supported** |
| 3 | sharing-attention-alone-costs-loss-at-equal-compute-at-twelve-modules | Where between eight and sixteen modules the shared model starts to end below the unshared one: the unshared modern model of twelve modules at width 256 reaches a lower loss than twelve modules sharing three attention chunks (7,231,984 stored weights), which compute the same. At eight modules three seeds did not separate the two and at sixteen the shared model is lower at every seed. The shared cell has its runs (round 29); the unshared cell has none. Supported would put a price on the dropped weights at this depth, open would say none is shown, and refuted that the shared model is the better one from twelve modules on. | `32000/l12-modern` below `32000/attn-c3-l12-modern`: not run | **open** |
| 3 | the-shared-models-lead-survives-a-regularised-unshared-model | The shared model's lead over the unshared sixteen-module model is not only regularisation: an unshared model given a regulariser of its own (dropout, or a weight decay chosen for it; every cell here trains with weight decay 0.1 and no dropout) still ends above the shared one at 128,000 steps. Round 30 left this open: the lead grew with training and the unshared model's validation curve levelled off first, rising a little at one seed of three. Round 33 removed the consistent lead by changing the unshared rate alone. A stronger weight decay would use the existing optimizer and leave the model unchanged, but it could no longer test whether extra regularisation was needed to close that gap. No separate regularisation run was made. | no cell | **open** |
| 4 | own-ends-beat-the-all-shared-map | At equal stored weights, giving the first and the last module chunks of their own and looping the modules between them beats sharing every chunk alike: with four chunks for eight modules in the modern architecture, the map 0 1 2 1 2 1 2 3 reaches a lower loss than the mod map 0 1 2 3 0 1 2 3, which stores the same weights. | `32000/both-ends-modern` below `32000/both-modern`: +0.0178, +0.0124, +0.0132 | **refuted** |
| 4 | sharing-attention-alone-costs-loss-at-equal-compute | Sharing attention is not free at equal compute: the unshared model of eight modules at width 256 reaches a lower loss than the same modules sharing two attention chunks, which multiply by the same number of weights per token and store 24% fewer. The differences are the price of those weights; refuted would mean attention weights can be dropped for nothing. | `32000/full` below `32000/attn-c2`: -0.0078, -0.0076, -0.0086 | **supported** |
| 4 | sharing-attention-alone-costs-loss-at-equal-compute-in-the-modern-architecture | Sharing attention is not free at equal compute in the modern architecture either: the unshared modern model of eight modules at width 256 reaches a lower loss than the same modules sharing two attention chunks through the mod map, which multiply by the same number of weights per token and store 24.5% fewer (4,865,184 against 6,444,192). In the classic architecture the unshared model is lower at every seed, by 0.008 on average. Both cells have their runs, so the status is computed from them: supported would put a price on the dropped weights, refuted would mean the shared model is the better one outright, and open that three seeds do not separate the two. | `32000/modern` below `32000/attn-c2-modern`: +0.0021, +0.0013, -0.0019 | **open** |
| 4 | the-shared-models-lead-holds-at-a-larger-width-and-text | The sixteen-module result is not a property of one small size: at a larger width, and on a training text a run does not pass over many times, sixteen modules sharing four attention chunks still end at or below the unshared model of the same compute and below whole chunks cycled at equal stored weights. Every cell here has width 256 or less and trains on 90 million bytes, of which a 32,000-step run draws about six times the length and a 128,000-step run about 23 times. The width axis ends at 256, and by an estimate from scaling, not a measurement, a sixteen-module model of width 512 does not train on the 8 GB card these runs used; the ledger holds no larger text. So no cell can settle this yet; it stays listed until one can. | no cell | **open** |
| 7 | the-map-matters-more-with-more-modules | With sixteen modules over the same four chunks, where a drawn map can differ from the mod map in more places than with eight, the mod map reaches a lower loss than a map drawn at random. Both cells store the weights of the eight-module shared model plus eight modules' norms, and compute twice as much per token. The loop prices the pair at 7.5 GPU-hours from the pace of eight modules; sixteen modules take about twice the time per step, so about 15. Five runs of the mod-map cell exist (its three short runs and two of its long sweep runs, 5.7 GPU-hours, at 0.23 seconds a step); the six that remain come to about 12.6 GPU-hours, over a 12-hour round. | `32000/both-l16-modern` below `32000/both-drawn-d1-l16-modern`: not run | **open** |
| 9 | picking-too-few-steps | A per-input pick loses only because training is short: at 128,000 steps the routed model reaches a lower loss than the fixed map. At 32,000 steps in the classic architecture every pick tried loses to its fixed map, over both banks and over each bank alone; more steps is the nearest condition left untested. | `128000/both-routed` below `128000/both`: not run | **open** |
| 9 | reuse-beats-fewer-modules | Eight modules reusing N chunks beat the plain model of N modules, which stores the same chunks and applies each once. | `32000/both-c1` below `32000/plain-l1`: -0.2580, -0.2593, -0.2622<br>`32000/both-c2` below `32000/plain-l2`: -0.0634, -0.0611, -0.0555<br>`32000/both` below `32000/plain-l4`: -0.0195, -0.0198, -0.0164 | **supported** |
| 9 | routing-beats-the-fixed-map | A per-input pick over the two banks beats the fixed map over the same banks. | `32000/both-routed` below `32000/both`: +0.0194, +0.0200, +0.0167<br>`32000/both-routed-argmax` below `32000/both`: +0.0361, +0.0310, +0.0304<br>`32000/both-routed-keys` below `32000/both`: +0.0224, +0.0168, +0.0167 | **refuted** |

### How a round picks its comparison

`python -m weightbank.loop --gpu-hours H` runs one round:

1. Take the open hypotheses that have an unfinished comparison, lowest priority number
   first, ledger order among equals.
2. Cost each unfinished comparison by the runs missing at named rates or under the run
   protocol of "Choosing the learning rate", at the seconds
   per step of the tried cell that differs on the fewest axes, the slowest among ties. A
   tried cell's seconds per step are those of its fastest run with a finite loss at any
   budget: a run that sat stopped or shared the card only gained time, so the fastest is the
   nearest to training alone.
3. Pick the first hypothesis with a comparison costing at most H GPU-hours, and its
   cheapest such comparison. Hypotheses passed over, as too costly or for a rate sweep that
   cannot go on, are named in the round.
4. Train what the two cells lack, one run at a time. Then rewrite the ledger's cells and statuses from the run files, and
   this report and chart from the ledger.

The estimate is a floor, since a rate sweep that lands on the edge of its grid adds runs,
and it prices a new value of an axis at the pace of the old one. A run's training seconds
are summed over its 500-step log windows, each window at the median pace of itself and the
two windows on either side, which leaves out a stretch of up to two windows that the
process sat stopped while other work held the card, keeps a pace that changes during
training, and does not count the validation pass after each window. The runs before round 2 recorded
the wall time inside their training loop instead, stops included; their files keep those
seconds, and the estimate reads past them by taking each cell's fastest run.
With no hypothesis to pick the loop trains nothing. An abandoned comparison is not picked again.

### Rounds

### Round 1: low-rank-correction

low-rank-correction (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-c1-r24 against 32000/both-c2, estimated at 2.5 GPU-hours.

32000/both-c1-r24 reached 1.0649 nats per byte with 1,780,736 stored weights at rate 0.002; 32000/both-c2 reached 1.0583 with 1,783,040 at rate 0.001. Lower minus higher by seed: +0.0094, +0.0081, +0.0023. low-rank-correction went from open to refuted.

8 runs, 4.8 GPU-hours of training against an estimate of 2.5; ledger rows written: `32000/both-c1-r24`, `8000/both-c1-r24`.

Read against one chunk without the correction, which reaches 1.1177 with 994,304 stored weights: the rank-24 correction recovers 0.0527 of the 0.0593 that a second chunk buys, for 2,304 fewer stored weights than the second chunk, and stops 0.0066 short of it. The GPU-hours are wall time inside the training loop, including stretches a run sat paused while other work used the card.

### Round 2: reuse-survives-the-modern-architecture

reuse-survives-the-modern-architecture (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-modern against 32000/plain-l4-modern, estimated at 3.3 GPU-hours.

32000/both-modern reached 1.0012 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/plain-l4-modern reached 1.0403 with 3,287,888 at rate 0.001. Lower minus higher by seed: -0.0425, -0.0422, -0.0326. reuse-survives-the-modern-architecture went from open to supported.

15 runs, 7.4 GPU-hours of training against an estimate of 3.3; ledger rows written: `32000/both-modern`, `32000/plain-l4-modern`, `8000/both-modern`, `8000/plain-l4-modern`.

In plain words: in a transformer built the way current ones are, eight modules that reuse four chunks by a fixed map beat four modules that own the same four chunks, at stored weights 2,048 apart (0.06%) and at every seed. The gain is 0.0391, where the same pair in the classic architecture gains 0.0186 (1.0134 against 1.0320), so the benefit of reuse does not come from the older design. What the round does not show: whether the shared model beats a modern model narrowed to the same stored weights, the better plain control in the classic architecture, which has no modern runs; whether a per-token pick fares differently in the modern architecture; and anything at another size or on other data. The modern cells trained at about twice the seconds per step of the fastest classic runs of the same shape, which the estimate, priced from classic cells, did not foresee; one more run in the rate sweep of the plain model accounts for the rest of the 7.4 GPU-hours.

### Round 3: sharing-beats-a-narrowed-modern-model

sharing-beats-a-narrowed-modern-model (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-modern against 32000/plain-w184-modern, estimated at 4.6 GPU-hours.

32000/both-modern reached 1.0012 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/plain-w184-modern reached 1.0133 with 3,360,024 at rate 0.001. Lower minus higher by seed: -0.0115, -0.0097, -0.0152. sharing-beats-a-narrowed-modern-model went from open to supported.

8 runs, 5.7 GPU-hours of training against an estimate of 4.6; ledger rows written: `32000/plain-w184-modern`, `8000/plain-w184-modern`.

In plain words: in a transformer built the way current ones are, eight modules sharing four chunks by a fixed map beat the plain model that keeps all eight modules and is narrowed to about the same stored weights, by 0.0121 on average and at every seed. Width 184 is the nearest width (a width is a multiple of 8, so that each of four heads rotates its dimensions in pairs) and stores 70,088 more weights than the shared model (2.1%), so the plain side is the larger; width 176 would store 6.4% fewer. If a modern plain model gains from width as the classic ones do, the margin at exactly equal stored weights is a little larger, which no second modern width has been run to show. This is the stronger of the two plain controls: round 2's margin over the plain model of four modules was 0.0391, and the narrowed control is 0.0270 below that one, which leaves 0.0121. The plain model of four modules reads 0.0083 worse in the modern architecture than in the classic one (1.0403 against 1.0320), while the shared model reads 0.0122 better (1.0012 against 1.0134) and the narrowed model 0.0081 better than the classic narrower curve at its stored weights (1.0133 against 1.0214). So of the two modern plain cells run, one reads worse than its classic counterpart and one better; no run isolates why. In the classic architecture the shared model is 0.0080 below the narrower curve at equal stored weights. What the round does not show: a modern plain curve (the control is one width, 2.1% larger, not an interpolation); another mix of depth and width at that storage; another size, bank size, budget or dataset; a per-token pick in the modern architecture; and compute, which is not held equal: the shared model runs eight modules at width 256, which multiply by about 1.9 times the weights per token of the narrowed model, though a training step took the same time for both, about 110 ms. The long budget moved the narrowed model's best rate from 0.002 to 0.001, by 0.0003 in loss, so the rate sweep added a run at 0.0005; that run is 1.0 of the 1.1 GPU-hours over the estimate, and the rest is pace, 111 ms a step against the 108 of the tried cell the estimate priced it from.

### Round 4: halving-stored-weights-costs-loss-at-equal-compute

halving-stored-weights-costs-loss-at-equal-compute (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/modern against 32000/both-modern, estimated at 4.6 GPU-hours.

32000/modern reached 0.9819 nats per byte with 6,444,192 stored weights at rate 0.001; 32000/both-modern reached 1.0012 with 3,289,936 at rate 0.002. Lower minus higher by seed: -0.0154, -0.0217, -0.0209. halving-stored-weights-costs-loss-at-equal-compute went from open to supported.

7 runs, 4.3 GPU-hours of training against an estimate of 4.6; ledger rows written: `32000/modern`, `8000/modern`.

In plain words: this is the pair to judge sharing by when compute is what is held equal. Both models run eight modules at width 256 and multiply by the same number of weights per token; the plain one owns all eight chunks of each kind and stores 6,444,192 weights, the shared one reuses four and stores 3,289,936, 51% as many. The plain model reaches 0.9819 and the shared one 1.0012, so halving the stored weights costs 0.0193 nats per byte on average, at every seed (0.0154, 0.0217, 0.0209), where each model's seeds have a standard deviation of 0.002 to 0.003. The price is small beside what the same halving costs a plain model that gives up modules or width: four modules at width 256 reach 1.0403, 0.0584 above the full plain model, and eight modules at width 184 reach 1.0133, 0.0314 above it. What the round does not show: the same pair at another size, bank size, budget or dataset, or the classic pair under one protocol (there the full model reads 0.9833 and the shared one 1.0134, 0.0301 apart). The plain model's best rate is 0.001 and the shared model's 0.002, each chosen on seed 0; the plain model at 0.002 reads 0.9852 at seed 0, 0.0017 above its run at 0.001.

### Round 5: the-mod-map-beats-a-map-drawn-at-random

the-mod-map-beats-a-map-drawn-at-random (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-modern against 32000/both-drawn-d1-modern, estimated at 2.9 GPU-hours.

32000/both-modern reached 1.0012 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/both-drawn-d1-modern reached 1.0208 with 3,289,936 at rate 0.002. Lower minus higher by seed: -0.0210, -0.0175, -0.0203. No status changed.

3 runs, 2.8 GPU-hours of training against an estimate of 2.9; ledger rows written: `32000/both-drawn-d1-modern`.

A drawn map is fixed for the whole run and the same at every training seed: each of the eight modules' chunks is drawn uniformly from a generator seeded with the draw's number alone, apart from the training seed, and a draw that leaves a chunk unused is thrown away whole and drawn again, so every map uses all four chunks and stores exactly the mod map's 3,289,936 weights; an unused chunk never has to be counted. It trains at the mod map's learning rate, 0.002, with no sweep of its own. Draw 1 is the map 0 1 1 2 2 2 3 1, numbering chunks in order of first use; it is worse than the mod map (0 1 2 3 0 1 2 3) at every seed, by 0.0196 on average: 1.0208 against 1.0012.

### Round 6: the-mod-map-beats-a-map-drawn-at-random

the-mod-map-beats-a-map-drawn-at-random (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-modern against 32000/both-drawn-d2-modern, estimated at 2.8 GPU-hours.

32000/both-modern reached 1.0012 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/both-drawn-d2-modern reached 1.0125 with 3,289,936 at rate 0.002. Lower minus higher by seed: -0.0135, -0.0099, -0.0104. No status changed.

3 runs, 2.9 GPU-hours of training against an estimate of 2.8; ledger rows written: `32000/both-drawn-d2-modern`.

A drawn map is fixed for the whole run and the same at every training seed: each of the eight modules' chunks is drawn uniformly from a generator seeded with the draw's number alone, apart from the training seed, and a draw that leaves a chunk unused is thrown away whole and drawn again, so every map uses all four chunks and stores exactly the mod map's 3,289,936 weights; an unused chunk never has to be counted. It trains at the mod map's learning rate, 0.002, with no sweep of its own. Draw 2 is the map 0 0 1 1 0 2 2 3, numbering chunks in order of first use; it is worse than the mod map at every seed, by 0.0113 on average: 1.0125 against 1.0012.

### Round 7: the-mod-map-beats-a-map-drawn-at-random

the-mod-map-beats-a-map-drawn-at-random (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-modern against 32000/both-drawn-d3-modern, estimated at 2.8 GPU-hours.

32000/both-modern reached 1.0012 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/both-drawn-d3-modern reached 1.0030 with 3,289,936 at rate 0.002. Lower minus higher by seed: -0.0051, +0.0030, -0.0033. No status changed.

3 runs, 3 GPU-hours of training against an estimate of 2.8; ledger rows written: `32000/both-drawn-d3-modern`.

A drawn map is fixed for the whole run and the same at every training seed: each of the eight modules' chunks is drawn uniformly from a generator seeded with the draw's number alone, apart from the training seed, and a draw that leaves a chunk unused is thrown away whole and drawn again, so every map uses all four chunks and stores exactly the mod map's 3,289,936 weights; an unused chunk never has to be counted. It trains at the mod map's learning rate, 0.002, with no sweep of its own. Draw 3 is the map 0 1 2 1 1 0 0 3, numbering chunks in order of first use; it is level with the mod map: 1.0030 against 1.0012, 0.0018 above on average with one seed of three below, inside the mod map's seed spread of 0.0029.

### Round 8: the-mod-map-beats-a-map-drawn-at-random

the-mod-map-beats-a-map-drawn-at-random (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-modern against 32000/both-drawn-d4-modern, estimated at 2.8 GPU-hours.

32000/both-modern reached 1.0012 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/both-drawn-d4-modern reached 1.0011 with 3,289,936 at rate 0.002. Lower minus higher by seed: -0.0015, +0.0030, -0.0011. No status changed.

3 runs, 3 GPU-hours of training against an estimate of 2.8; ledger rows written: `32000/both-drawn-d4-modern`.

A drawn map is fixed for the whole run and the same at every training seed: each of the eight modules' chunks is drawn uniformly from a generator seeded with the draw's number alone, apart from the training seed, and a draw that leaves a chunk unused is thrown away whole and drawn again, so every map uses all four chunks and stores exactly the mod map's 3,289,936 weights; an unused chunk never has to be counted. It trains at the mod map's learning rate, 0.002, with no sweep of its own. Draw 4 is the map 0 1 2 3 1 1 1 0, numbering chunks in order of first use; it is level with the mod map: 1.0011 against 1.0012, with one seed of three below. With this round all four drawn maps have run, so five distinct maps have been trained, the mod map among them. In plain words: which module uses which chunk matters, and by more than the training seed does. The five maps' mean losses run from 1.0011 to 1.0208, a standard deviation across maps of 0.0087, where the three training seeds of one map have a standard deviation of 0.0015 on average (0.0006 to 0.0029). The hypothesis stays open by its own rule, because two of the four drawn maps are not separated from the mod map: two are worse at every seed and two are level, each below it at seed 1 alone. The two that lose each put three pairs of neighbouring modules on one chunk and the two that are level put two; the mod map puts none. Four draws do not separate that from how unevenly a map loads its chunks, or from which modules share with the first and the last, or from the learning rate, which was chosen for the mod map and used for every map. What the rounds do not show: more than four draws, another bank size, more modules over the same bank (an open hypothesis in the ledger), or a map chosen on purpose.

### Round 9: picking-lock-in

picking-lock-in (priority 3) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both against 32000/both-frozen-picks, estimated at 7.6 GPU-hours.

32000/both reached 1.0134 nats per byte with 3,360,512 stored weights at rate 0.002; 32000/both-frozen-picks reached 1.0683 with 3,394,952 at rate 0.002. Lower minus higher by seed: -0.0472, -0.0627, -0.0547. picking-lock-in went from open to supported.

7 runs, 4.3 GPU-hours of training against an estimate of 7.6; ledger rows written: `32000/both-frozen-picks`, `8000/both-frozen-picks`.

In plain words: after a quarter of training each module was fixed, for the rest of the run, to the chunk its router picked most often, and the result is far worse than the mod map: 1.0683 against 1.0134, above it at every seed by 0.047 to 0.063. It is also worse than letting the router go on picking per token, which reaches 1.0321, by 0.036. At every seed the frozen maps leave chunks out: the attention bank ends on two of its four chunks and the feed-forward bank on three, with four to six modules in a row on one feed-forward chunk. The model keeps storing chunks no module uses and ends above the mod map with two chunks, which stores about half the weights and reaches 1.0583. The logged loss rises from 1.20 to 1.32 across the freeze. The status is supported by the hypothesis's own rule, that the frozen model loses to the mod map; the round does not show that the routed model loses because it is locked into that map, since the routed model beats the frozen one and its most common picks at the end of training differ from the frozen map in five of six banks. What the round does not show: a freeze at another point of training, a model trained from the start on one of these collapsed maps, which would separate the layout from the cost of the switch, or whether router and chunks chase each other, which is the next comparison and needs the model whose router is stopped.

### Round 10: picking-chase

picking-chase (priority 3) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-stopped-router against 32000/both-routed, estimated at 7.6 GPU-hours.

32000/both-stopped-router reached 1.0336 nats per byte with 3,394,952 stored weights at rate 0.002; 32000/both-routed reached 1.0321 with 3,394,952 at rate 0.002. Lower minus higher by seed: +0.0004, +0.0030, +0.0011. picking-worse-function went from open to refuted.

8 runs, 9.4 GPU-hours of training against an estimate of 7.6; ledger rows written: `32000/both-stopped-router`, `8000/both-stopped-router`.

In plain words: the router's weights were held still after a quarter of training while every module went on picking per token, and the model ends where the one whose router keeps learning ends: 1.0336 against 1.0321, 0.0015 above it on average, higher at every seed and inside its own seed standard deviation of 0.0026. So picking-chase stays open by its rule with its comparison finished: stopping the router does not help, which leans against router and chunks chasing each other as the reason the pick loses, without refuting it. The same runs finish the comparison of picking-worse-function, which no round had to pick because both its cells now have runs: frozen picks are worse than the stopped router at every seed, by 0.0274, 0.0397 and 0.0369, so that hypothesis is refuted: under the routers these models learn, picking per token is the better use of them. Together with round 9: what the router learns after the first quarter makes no measurable difference to the pick's 0.019 over the mod map, and a model committed to the routers' most common picks does much worse than the mod map. What the rounds do not show is whether a per-token pick laid over a good assignment would match the mod map; two open hypotheses in the ledger ask for that and neither has a cell. The rate sweep ran three long rates (0.001, 0.002, 0.004) because 0.002, the best of the first two long runs, led the other by 0.0099, more than the margin of 0.005, which is one run and 1.6 GPU-hours beyond the estimate; of the rest of the 9.4 against 7.6, 0.1 is the three short runs, at 194 to 210 ms a step where the estimate priced 180, and the remainder is rounding.

### Round 11: own-ends-beat-the-all-shared-map

own-ends-beat-the-all-shared-map (priority 4) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-ends-modern against 32000/both-modern, estimated at 2.9 GPU-hours.

32000/both-ends-modern reached 1.0157 nats per byte with 3,289,936 stored weights at rate 0.002; 32000/both-modern reached 1.0012 with 3,289,936 at rate 0.002. Lower minus higher by seed: +0.0178, +0.0124, +0.0132. own-ends-beat-the-all-shared-map went from open to refuted.

3 runs, 3 GPU-hours of training against an estimate of 2.9; ledger rows written: `32000/both-ends-modern`.

In plain words: a fixed map that gives the first and the last module chunks of their own and cycles the six modules between them through the other two chunks, 0 1 2 1 2 1 2 3, is worse than the mod map at the same stored weights: 1.0157 against 1.0012, above it at every seed by 0.0178, 0.0124 and 0.0132. It trained at the mod map's learning rate with no sweep of its own. With the bank held at four chunks, own ends leave two chunks for six modules. What the round does not show: own ends added on top of a shared middle at more stored weights, a larger bank, or a rate chosen for this map.

### Round 12: a-pick-freed-from-the-fixed-map-beats-the-fixed-map

a-pick-freed-from-the-fixed-map-beats-the-fixed-map (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-freed against 32000/both, estimated at 7.6 GPU-hours.

32000/both-freed reached 1.0320 nats per byte with 3,394,952 stored weights at rate 0.002; 32000/both reached 1.0134 with 3,360,512 at rate 0.002. Lower minus higher by seed: +0.0189, +0.0143, +0.0226. a-pick-freed-from-the-fixed-map-beats-the-fixed-map went from open to refuted.

7 runs, 6.5 GPU-hours of training against an estimate of 7.6; ledger rows written: `32000/both-freed`, `8000/both-freed`.

In plain words: a per-token pick that starts as the mod map does not beat the mod map. The choices: the pick is freed after a quarter of training (the point the frozen and stopped diagnostics use), and it leaves the map by a bonus of 6 on the score of the module's mod-map chunk that falls in a straight line to nothing by half of training, so the last half trains, and the evaluation uses, the router alone. The freed model ends at 1.0320 against the mod map's 1.0134, above it at every seed by 0.0189, 0.0143 and 0.0226, and level with the pick learned from the first step (1.0321; freed minus learned by seed -0.0005, -0.0057, +0.0059, inside the freed model's seed spread, so that hypothesis stays open by the rule). How far the picks moved: in the feed-forward bank not at all (the router reproduces the mod map on every validation token at two seeds and on all but 108 of 40 million picks at the third); in the attention bank 29%, 22% and 43% of picks are off the map, and 7, 7 and 5 of the 8 modules still pick their mod-map chunk most often. The logged validation loss tracks the mod map's up to the handover and is 0.03 to 0.06 above it a thousand steps later; the distance never closes. So this model's feed-forward picks are the mod map's and its attention picks are a per-token pick laid over the mod map, and it ends level with the pick learned from the start. What the round does not show: a pick freed later, a bonus that decays more slowly or never reaches nothing, or a pick freed in one bank only.

### Round 13: a-pick-held-to-an-even-assignment-closes-the-distance

a-pick-held-to-an-even-assignment-closes-the-distance (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-held against 32000/both-routed, estimated at 7.6 GPU-hours.

32000/both-held reached 1.0346 nats per byte with 3,394,952 stored weights at rate 0.001; 32000/both-routed reached 1.0321 with 3,394,952 at rate 0.002. Lower minus higher by seed: +0.0008, +0.0036, +0.0030. a-pick-held-to-an-even-assignment-closes-the-distance went from open to refuted; a-pick-held-to-an-even-assignment-beats-the-fixed-map went from open to refuted.

8 runs, 9.9 GPU-hours of training against an estimate of 7.6; ledger rows written: `32000/both-held`, `8000/both-held`.

In plain words: a standing bonus of 2 toward the mod map did not keep the routers on it, and the model ends 0.0025 above the free per-token pick, about one seed spread. The held pick reaches 1.0346 at rate 0.001 (1.0324, 1.0372, 1.0342), against 1.0321 for the free per-token pick (held minus free +0.0008, +0.0036, +0.0030) and 1.0134 for the mod map (held minus mod map +0.0202, +0.0236, +0.0197). The routers outvoted the bonus: 62%, 59% and 59% of feed-forward picks and 57%, 74% and 61% of attention picks are off the mod map, and the mod-map chunk is the most common pick of 3, 4 and 4 of the 8 modules in the feed-forward bank and 3 of 8 in the attention bank at every seed; the free per-token pick, whose chunk numbering nothing ties to the map, has 78% to 81% and 69% to 81% off it and 1 to 3 modules there, so the bonus moved feed-forward picks about 20 points toward the map and attention picks about 11 (18, 7 and 8 by seed). So the two hypotheses are refuted by the rule for the pick that was trained, a standing bonus of 2 (against the mod map by a wide margin; against the free pick the mean difference clears the larger seed spread by 0.00004 on the ledger's four-decimal losses and would not on unrounded ones), and the round does not test an assignment that is kept even: none was kept. What the round does not show: a pick whose assignment is kept by force, which the kept pick's hypotheses ask for.

### Round 14: a-pick-kept-on-the-fixed-map-beats-the-fixed-map

a-pick-kept-on-the-fixed-map-beats-the-fixed-map (priority 3) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-kept against 32000/both, estimated at 7.9 GPU-hours.

32000/both-kept reached 1.0618 nats per byte with 3,394,952 stored weights at rate 0.002; 32000/both reached 1.0134 with 3,360,512 at rate 0.002. Lower minus higher by seed: +0.0425, +0.0584, +0.0441. a-pick-kept-on-the-fixed-map-beats-the-fixed-map went from open to refuted; a-pick-kept-on-the-fixed-map-beats-a-pick-learned-from-the-start went from open to refuted.

8 runs, 10.6 GPU-hours of training against an estimate of 7.9; ledger rows written: `32000/both-kept`, `8000/both-kept`.

In plain words: a per-token pick forced back onto the mod map by a rule is worse than the mod map and worse than the free per-token pick. The kept pick reaches 1.0618 at rate 0.002 (1.0547, 1.0720, 1.0586): above the mod map by 0.0425, 0.0584 and 0.0441 and above the free pick by 0.0231, 0.0384 and 0.0274. The rule held most of the assignment: 44%, 39% and 42% of feed-forward picks and 24%, 41% and 39% of attention picks are off the map, and the mod-map chunk is the most common pick of 8, 8 and 7 of the 8 feed-forward modules and 8, 6 and 7 of the 8 attention modules, so the condition in the hypotheses' statements (every module) holds at the first seed only. Eight of the 48 modules (two banks, three seeds) ended with no bonus; the other 40 ended with one between 118 and 811, where the held pick's whole bonus was 2. Of the 40 modules that carry a bonus, 24 still ended under the rule's 60% on the map on validation text, as low as 38%; a bonus grows only while its module is short of the share, so the rule lagged its routers for most of training. So the round measures a rule and its routers pulling against each other. What the round does not show: what a router that settles on the mod map of its own accord would reach, a rule with a ceiling on the bonus, or the same rule over a drawn map.

### Round 15: a-per-token-pick-over-the-feed-forward-bank-alone-beats-the-fixed-map-over-it

a-per-token-pick-over-the-feed-forward-bank-alone-beats-the-fixed-map-over-it (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/ff-routed against 32000/ff, estimated at 4.8 GPU-hours.

32000/ff-routed reached 1.0090 nats per byte with 4,430,404 stored weights at rate 0.002; 32000/ff reached 1.0044 with 4,413,184 at rate 0.002. Lower minus higher by seed: +0.0057, +0.0044, +0.0037. a-per-token-pick-over-the-feed-forward-bank-alone-beats-the-fixed-map-over-it went from open to refuted.

8 runs, 3.3 GPU-hours of training against an estimate of 4.8; ledger rows written: `32000/ff`, `8000/ff`.

In plain words: with only the feed-forward bank shared, picking a chunk per token is worse than the mod map over the same bank. The mod map reaches 1.0044 at rate 0.002 (1.0041, 1.0055, 1.0037) and the per-token pick 1.0090 (1.0098, 1.0099, 1.0074): the pick is above at every seed, by 0.0046 on average, three times the larger seed spread (0.0014), while storing 17,220 more weights for its routers. So the one bank where no token reads through another token's pick still pays for picking; the cost is about a quarter of what the pick costs over both banks (0.019). The runs of this round also record a held-out loss, on the last 5 MB of enwik8, which choose no learning rate: the mod map's are 0.9954, 0.9972 and 0.9964. The per-token cell was trained before that score existed and its runs kept no weights, so the comparison is read on validation loss, as every comparison here is; the held-out score will stand beside any cell trained from now on. What the round does not show: the attention bank alone, which is the next comparison, and whether the two costs add up to the cost over both banks.

### Round 16: a-per-token-pick-over-the-attention-bank-alone-loses-to-the-fixed-map

a-per-token-pick-over-the-attention-bank-alone-loses-to-the-fixed-map (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/attn against 32000/attn-routed, estimated at 4.8 GPU-hours.

32000/attn reached 0.9877 nats per byte with 5,462,784 stored weights at rate 0.002; 32000/attn-routed reached 1.0137 with 5,480,004 at rate 0.002. Lower minus higher by seed: -0.0237, -0.0244, -0.0299. a-per-token-pick-over-the-attention-bank-alone-loses-to-the-fixed-map went from open to supported.

8 runs, 3.4 GPU-hours of training against an estimate of 4.8; ledger rows written: `32000/attn`, `8000/attn`.

In plain words: with only the attention bank shared, picking a chunk per token is much worse than the mod map over the same bank. The mod map reaches 0.9877 at rate 0.002 (0.9880, 0.9875, 0.9875) and the per-token pick 1.0137 (1.0117, 1.0119, 1.0174): the pick is above at every seed, by 0.0260 on average, eight times the larger seed spread (0.0032). Round 15 measured the same in the feed-forward bank alone: 0.0046. So both banks pay for picking per token and the attention bank pays between five and six times as much. The two costs come to 0.031 together, more than the 0.019 the pick costs over both banks at once, so they do not add; no pick tried, in either bank or both, reaches its fixed map at any seed. The mod map's held-out losses, on the last 5 MB of enwik8, which choose no learning rate, are 0.9810, 0.9817 and 0.9813; the per-token cell was trained before that score existed, so the comparison is read on validation loss. What the round does not show: why attention pays more. One reading is that each token writes its key and value under its own chunk while queries read them under another; no run here separates that from the router's cost in training.

### Round 17: compress-a-trained-model

compress-a-trained-model (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/both-fitted against 32000/both, estimated at 2.3 GPU-hours.

32000/both-fitted reached 1.0220 nats per byte with 3,360,512 stored weights at rate 0.004; 32000/both reached 1.0134 with 3,360,512 at rate 0.002. Lower minus higher by seed: +0.0107, +0.0090, +0.0059. compress-a-trained-model went from open to refuted.

9 runs, 6.6 GPU-hours of training against an estimate of 2.3; ledger rows written: `32000/both-fitted`, `8000/both-fitted`.

In plain words: training the modules unshared for half of the steps and then fitting the bank to them ends worse than sharing from the first step. The fitted model reaches 1.0220 at rate 0.004 (1.0229, 1.0226, 1.0204) against the mod map's 1.0134 from scratch (1.0122, 1.0136, 1.0145): above at every seed, by 0.0085 on average, at the same stored weights and steps. Each run recorded its loss right after the fit, and it says why: at the three seeds the unshared model stood at 1.1002, 1.1036 and 1.1006 on the first 2,048 validation windows just before the fit and at 3.2156, 3.3587 and 3.2130 just after it. The fit, with hidden units and heads matched before the mean, lost most of what the unshared half had learned, in all nine runs of the round (3.11 to 3.58 after the fit). So the second half is a shared model trained for 16,000 steps from a poor start under the low end of the rate schedule, and this cell's sweep chose a higher rate (0.004) than any other shared cell; that it comes within 0.009 of 32,000 shared steps is no evidence that the fit helped. This agrees with the fit to a published model: modules trained apart have no weights in common to average, matched or not. Held-out losses of the fitted runs, on the last 5 MB of enwik8: 1.0131, 1.0131 and 1.0101; the mod map's runs were trained before that score existed. The round's 6.6 GPU-hours against an estimate of 2.3 are training seconds measured while other work shared the card, and a rate sweep that went one rate further than the least. What the round does not show: a fit that keeps the function instead of the weights (distilling the unshared model into the bank), or modules pulled toward one another during the unshared half so that a mean loses little.

### Round 18: sharing-attention-alone-beats-a-narrowed-model

sharing-attention-alone-beats-a-narrowed-model (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 12 GPU-hours; the cheapest is 32000/attn-c2 against 32000/plain-w224, estimated at 2.3 GPU-hours.

32000/attn-c2 reached 0.9913 nats per byte with 4,936,448 stored weights at rate 0.002; 32000/plain-w224 reached 0.9980 with 5,012,928 at rate 0.002. Lower minus higher by seed: -0.0049, -0.0102, -0.0050. sharing-attention-alone-beats-a-narrowed-model went from open to supported.

8 runs, 4.4 GPU-hours of training against an estimate of 2.3; ledger rows written: `32000/attn-c2`, `8000/attn-c2`.

In plain words: eight modules that share two attention chunks through the mod map and own their feed-forward weights beat a plain model narrowed to about the same stored weights. The shared model reaches 0.9913 at rate 0.002 (0.9897, 0.9919, 0.9923) with 4,936,448 stored weights; the plain model of width 224 reaches 0.9980 (0.9946, 1.0021, 0.9973) with 5,012,928, 1.5% more: the shared model is lower at every seed, by 0.0067 on average. The plain model of six modules at width 256, which stores within 512 weights of it, reaches 1.0019 (1.0043, 1.0002, 1.0011), 0.0106 above. Read against the plain curve at equal stored weights, sharing the feed-forward bank alone is on the curve (0.0003 below), sharing the attention bank alone is 0.0055 below at four chunks and 0.0075 below at two, and sharing both at four chunks is 0.0080 below: most of what fixed sharing buys over a narrower model appears to come from the attention bank. Those four gaps are read at four different stored weights, one cell each, so they order the banks and do not measure a share. Stored weights are held equal here and compute is not: the shared model does the arithmetic of the full-width eight-module model, about 1.3 times the width-224 model's multiplications per token, and against the unshared model of its own compute (0.9833 at 6,515,456 weights) it gives up 0.0080 for 24% fewer weights. Held-out losses of the shared runs, on the last 5 MB of enwik8: 0.9817, 0.9853 and 0.9850; the plain cells were trained before that score existed, so the comparison is read on validation loss. What the round does not show: the same comparison in the modern architecture, at one attention chunk, at more steps, or on another dataset; sharing attention across layers is known from published work, so this places where the gain sits in this setup and is not yet something new to offer.

### Round 19: sharing-attention-alone-survives-the-modern-architecture

sharing-attention-alone-survives-the-modern-architecture (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 20 GPU-hours; the cheapest is 32000/attn-c2-modern against 32000/plain-w224-modern, estimated at 7.5 GPU-hours.

32000/attn-c2-modern reached 0.9814 nats per byte with 4,865,184 stored weights at rate 0.001; 32000/plain-w224-modern reached 0.9946 with 4,952,368 at rate 0.0005. Lower minus higher by seed: -0.0123, -0.0136, -0.0139. sharing-attention-alone-survives-the-modern-architecture went from open to supported.

16 runs, 12.5 GPU-hours of training against an estimate of 7.5; ledger rows written: `32000/attn-c2-modern`, `32000/plain-w224-modern`, `8000/attn-c2-modern`, `8000/plain-w224-modern`.

In plain words: the gain from sharing attention alone holds in the modern architecture, and the gain measured there is larger (the two pairs also differ in the rates chosen, so the architecture is not isolated as the cause). Eight modern modules that share two attention chunks through the mod map and own their feed-forward weights reach 0.9814 at rate 0.001 (0.9814, 0.9814, 0.9813) with 4,865,184 stored weights; the plain modern model narrowed to width 224 reaches 0.9946 at rate 0.0005 (0.9937, 0.9950, 0.9952) with 4,952,368, 1.8% more: the shared model is lower at every seed, by 0.0133 on average, where the classic pair is 0.0067 apart. Both cells are new runs, so both carry the held-out loss on the last 5 MB of enwik8, which selected nothing: 0.9772, 0.9770 and 0.9793 shared against 0.9935, 0.9943 and 0.9920 plain, shared minus plain -0.0163, -0.0173 and -0.0127. The status is computed on validation loss, as for every older cell. Stored weights are held nearly equal here and compute is not: the shared model multiplies by the weights of the full-width model, about 1.3 times the width-224 model's per token. Against the unshared modern model of its own compute (0.9819 at 6,444,192 weights; 0.9835, 0.9827, 0.9794) the shared model is 0.0005 lower on average, lower at two seeds and higher at one, inside the unshared model's seed spread: three seeds do not separate them, and the shared model stores 24.5% fewer weights. The shared cell chose rate 0.001, the lower of the two rates its long sweep ran (0.002 ended at 0.9833 on seed 0); the plain cell chose 0.0005 with 0.00025, 0.001 and 0.002 also run, and the unshared model of equal compute chose 0.001, likewise the lower of the two it ran. What the round does not show: one attention chunk, more steps, another dataset or a larger model; and sharing attention across layers is published, so the comparison this design still owes is against published cyclic sharing of whole layers at equal stored weights, which is open in the ledger.

### Round 20: sharing-attention-alone-beats-sharing-whole-modules-at-equal-stored-weights

sharing-attention-alone-beats-sharing-whole-modules-at-equal-stored-weights (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 20 GPU-hours; the cheapest is 32000/attn-c2-modern against 32000/both-c6-modern, estimated at 4.6 GPU-hours.

32000/attn-c2-modern reached 0.9814 nats per byte with 4,865,184 stored weights at rate 0.001; 32000/both-c6-modern reached 0.9847 with 4,867,064 at rate 0.002. Lower minus higher by seed: -0.0045, -0.0058, +0.0002. No status changed.

7 runs, 6 GPU-hours of training against an estimate of 4.6; ledger rows written: `32000/both-c6-modern`, `8000/both-c6-modern`.

In plain words: the seeds disagree, so this round does not show that sharing attention alone beats the published form of sharing. Eight modern modules cycling through six whole chunks, attention and feed-forward together, reach 0.9847 at rate 0.002 (0.9859, 0.9872, 0.9811) with 4,867,064 stored weights; the same modules sharing two attention chunks and owning their feed-forward weights reach 0.9814 (0.9814, 0.9814, 0.9813) with 4,865,184, at the same compute per token. Attention-only sharing is lower at two seeds, by 0.0045 and 0.0058, and 0.0002 higher at the third; it is lower by 0.0034 on average, about the six-chunk cell's seed spread of 0.003, so the hypothesis stays open. Both cells carry the held-out loss: 0.9772, 0.9770 and 0.9793 against 0.9820, 0.9810 and 0.9775, attention-only minus whole chunks -0.0048, -0.0040 and +0.0018, the same two seeds below and the same one above. The whole-chunk cell chose rate 0.002, the higher of the two its long sweep ran (0.001 ended at 0.9879 on seed 0); 0.004 was not run. On validation loss the attention-only seeds lie within 0.0002 of one another and the whole-chunk seeds within 0.006; on the held-out loss the two spreads are 0.002 and 0.005, so the difference in spread is not a finding. What would settle the pair is more seeds of both cells, and a round trains three; the comparison the ledger can run is a harder one for attention-only sharing, one attention chunk for every module (4,602,016 stored weights, 5.4% fewer) against these six whole chunks, added as its own hypothesis.

### Round 21: one-attention-chunk-beats-six-whole-chunks-that-store-more

one-attention-chunk-beats-six-whole-chunks-that-store-more (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 20 GPU-hours; the cheapest is 32000/attn-c1-modern against 32000/both-c6-modern, estimated at 4.4 GPU-hours.

32000/attn-c1-modern reached 0.9932 nats per byte with 4,602,016 stored weights at rate 0.002; 32000/both-c6-modern reached 0.9847 with 4,867,064 at rate 0.002. Lower minus higher by seed: +0.0063, +0.0051, +0.0140. one-attention-chunk-for-every-module-costs-loss-at-equal-compute-in-the-modern-architecture went from open to supported; one-attention-chunk-beats-six-whole-chunks-that-store-more went from open to refuted.

7 runs, 8 GPU-hours of training against an estimate of 4.4; ledger rows written: `32000/attn-c1-modern`, `8000/attn-c1-modern`.

In plain words: at three seeds, sharing attention all the way costs loss in this model. Eight modern modules that all use one attention chunk and own their feed-forward weights reach 0.9932 at rate 0.002 (0.9922, 0.9923, 0.9951) with 4,602,016 stored weights. Six whole chunks cycled through the same eight modules, which store 5.8% more, reach 0.9847 (0.9859, 0.9872, 0.9811): the one-chunk model is higher at every seed, by 0.0063, 0.0051 and 0.0140, so the hypothesis is refuted. On the held-out loss, which both cells carry, it is 0.9864, 0.9879 and 0.9906 against 0.9820, 0.9810 and 0.9775: higher by 0.0044, 0.0069 and 0.0131. The same runs settle a second hypothesis: against the unshared modern model of its compute (0.9819; 0.9835, 0.9827, 0.9794) one attention chunk costs 0.0087, 0.0096 and 0.0157, 0.0113 on average, for 28.6% fewer stored weights, where two attention chunks were not separated from it at three seeds for 24.5% fewer; that cost is on validation loss alone, since the unshared runs carry no held-out loss. Going from two attention chunks to one saves 5.4% of the stored weights and costs 0.0118 on average (0.0108, 0.0109, 0.0138 by seed). The one-chunk cell chose rate 0.002, the higher of the two its long sweep ran (0.001 ended at 0.9963 on seed 0). What the round does not show: where between two chunks and one the cost begins in a deeper model, since eight modules have no bank size between them; and whether attention-only sharing at two chunks beats whole-chunk sharing at equal stored weights, which round 20 left open with its seeds disagreeing.

### Round 22: sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules

sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 60 GPU-hours; the cheapest is 32000/attn-l16-modern against 32000/both-c12-l16-modern, estimated at 18.7 GPU-hours.

32000/attn-l16-modern reached 0.9443 nats per byte with 9,598,784 stored weights at rate 0.002; 32000/both-c12-l16-modern reached 0.9489 with 9,602,544 at rate 0.002. Lower minus higher by seed: -0.0049, -0.0016, -0.0074. sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules went from open to supported.

15 runs, 24.1 GPU-hours of training against an estimate of 18.7; ledger rows written: `32000/attn-l16-modern`, `32000/both-c12-l16-modern`, `8000/attn-l16-modern`, `8000/both-c12-l16-modern`.

In plain words: at sixteen modules, sharing attention alone ends below cycling whole layers at the same stored weights and the same compute, at every seed on validation loss. Sixteen modern modules that share four attention chunks through the mod map and own their feed-forward weights reach 0.9443 at rate 0.002 (0.9442, 0.9455, 0.9432) with 9,598,784 stored weights. Sixteen modules cycling through twelve whole chunks reach 0.9489 at rate 0.002 (0.9491, 0.9471, 0.9506) with 9,602,544, 0.04% more. Attention-only minus whole by seed: -0.0049, -0.0016, -0.0074, so by the ledger's rule the hypothesis is supported: lower at every seed, by a mean margin (0.0046) above both cells' seed spread (0.0012 and 0.0018). On the held-out loss, which both cells carry, the seeds do not all agree: 0.9424, 0.9441 and 0.9413 against 0.9461, 0.9422 and 0.9484, so -0.0037, +0.0019 and -0.0071. Statuses are computed on validation loss, as for every earlier cell; a reader who weighs the held-out loss equally has two seeds of three. The difference is small, about half a percent of the loss, at one size, one dataset and three seeds. The two cells' rate sweeps stopped at different places under the one rule: the attention-only cell ran 0.001, 0.002 and 0.004 at the long budget on seed 0 (0.9443, 0.9442, 0.9519), the whole-chunk cell 0.001 and 0.002 (0.9521, 0.9491), so the whole-chunk arm ended at the highest rate it ran and 0.004 is untried for it. Both cells store 75.2% of the unshared sixteen-module model's 12,756,800 weights; that model has no runs, so what the dropped quarter costs at this depth is not measured. Both cells trained inside the card's memory: 3,691 and 3,713 MiB at their peak in training. The round took 24.1 GPU-hours in 15 runs against an estimate of 18.7; one more run, the attention-only cell's third seed, stopped on a GPU error near step 29,500 of 32,000 and was trained again from the start. What a reader would ask next is in the ledger as four hypotheses: the same pair at 8,000 steps, the unshared model at sixteen modules, the pair at twelve modules, and the whole-chunk arm at rate 0.004.

### Round 23: a-map-training-can-reorder-from-the-mod-map-beats-the-mod-map

a-map-training-can-reorder-from-the-mod-map-beats-the-mod-map (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 33 GPU-hours; the cheapest is 32000/attn-movable-c2-modern against 32000/attn-c2-modern, estimated at 2.8 GPU-hours.

32000/attn-movable-c2-modern reached 0.9815 nats per byte with 4,865,184 stored weights at rate 0.001; 32000/attn-c2-modern reached 0.9814 with 4,865,184 at rate 0.001. Lower minus higher by seed: +0.0001, +0.0001, +0.0003. a-map-training-can-reorder-from-the-mod-map-beats-the-mod-map went from open to refuted.

3 runs, 3.7 GPU-hours of training against an estimate of 2.8; ledger rows written: `32000/attn-movable-c2-modern`.

In plain words: the map moved, and it made no difference worth the name. Eight modern modules sharing two attention chunks, with a map that starts as the mod map and that training can reorder, reach 0.9815 at rate 0.001 (0.9815, 0.9815, 0.9816) with 4,865,184 stored weights; the same modules with the mod map kept fixed reach 0.9814 (0.9814, 0.9814, 0.9813) with the same weights at the same rate. Movable minus fixed by seed: +0.0001, +0.0001, +0.0003. Both cells' seeds lie within 0.0001 of their means, so by the ledger's rule the hypothesis is refuted: the movable map is higher at every seed, by a mean margin of 0.0002 against seed spreads of 0.0001. In size the two are level, 0.0002 apart on average. On the held-out loss it is 0.9787, 0.9768 and 0.9785 against 0.9772, 0.9770 and 0.9793: +0.0015, -0.0002 and -0.0008, no side. What the map did was the same in kind at every seed. The mod map is 0 1 0 1 0 1 0 1. The leads of the first two modules, 2 at the start, fell to nothing in the first 3,200 to 5,000 steps and the third module's by step 8,200 to 11,000. The second module then preferred the first module's chunk outright for some thousands of steps (its lead went as low as -0.25, -0.24 and -0.44) before coming back to a tie; the three modules crossed the tie back and forth 1,075, 797 and 891 times in the three runs, the first module until about step 22,000 to 25,000 and the third to the end. The second module spent 83%, 83% and 84% of training on the first module's chunk, the first module 11%, 10% and 13% on the other chunk, and the third under 1%; every run ended on the map 0 0 0 1 0 1 0 1. The fourth module's lead fell slowly and never reached nothing (0.57, 0.18 and 0.40 at the end); the last four modules' leads grew, to between 2.9 and 7.3. So for most of training (70% to 73% of the steps) the first three modules computed with one attention chunk, and the loss ended where the mod map's ends. What it shows: the scores' signal does move a map, the same way each time, the early modules are the ones it moves, and the last four modules are held to the mod map more firmly as training goes on, while the fourth module's lead was still falling at the end. What it does not show: that the map it settled near is better or worse as a fixed map from the first step, which no cell here trains; nor what a different starting lead or a rule against crossing back would do. A module at a tie changes its whole attention chunk from one step to the next, hundreds of times, and the loss did not suffer by more than 0.0003. Against the construction's aim: it started as the mod-map model, it did move, and it did not end below the mod map. 3 runs, 3.7 GPU-hours against an estimate of 2.8; no run was lost.

### Round 24: sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-and-8000-steps

sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-and-8000-steps (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 20 GPU-hours; the cheapest is 8000/attn-l16-modern against 8000/both-c12-l16-modern, estimated at 2.1 GPU-hours.

8000/attn-l16-modern reached 1.0069 nats per byte with 9,598,784 stored weights at rate 0.001; 8000/both-c12-l16-modern reached 1.0214 with 9,602,544 at rate 0.001. Lower minus higher by seed: -0.0141, -0.0148, -0.0148. sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-and-8000-steps went from open to supported.

4 runs, 2.6 GPU-hours of training against an estimate of 2.1; ledger rows written: `8000/attn-l16-modern`, `8000/both-c12-l16-modern`.

In plain words: the sixteen-module result is there at a quarter of the training budget too, and larger. At 8,000 steps and the first-budget rate of 0.001, sixteen modern modules sharing four attention chunks reach 1.0069 (1.0066, 1.0077, 1.0063) with 9,598,784 stored weights; sixteen cycling through twelve whole chunks reach 1.0214 (1.0207, 1.0225, 1.0211) with 9,602,544. Attention-only minus whole by seed: -0.0141, -0.0148, -0.0148, so the hypothesis is supported, and on the held-out loss the seeds agree: 0.9998, 0.9990 and 0.9996 against 1.0133, 1.0139 and 1.0134, -0.0135, -0.0149 and -0.0138. On validation loss the difference at 8,000 steps is three times the one at 32,000 (0.0046 on average). The two budgets trained at different rates, 0.001 here and 0.002 there, so how much of that narrowing is the longer training and how much the rate is not separated. Both cells trained at 0.001, as every 8,000-step cell does. At seed 0 the whole-chunk cell also ran 0.002 at this budget and did better there, 1.0193; against that run the attention-only cell at its own best short rate is still 0.0127 lower, one seed. 4 runs, 2.6 GPU-hours against an estimate of 2.1; no run was lost.

### Round 25: sharing-attention-alone-costs-loss-at-equal-compute-at-sixteen-modules

sharing-attention-alone-costs-loss-at-equal-compute-at-sixteen-modules (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 18 GPU-hours; the cheapest is 32000/l16-modern against 32000/attn-l16-modern, estimated at 9.3 GPU-hours.

32000/l16-modern reached 0.9496 nats per byte with 12,756,800 stored weights at rate 0.001; 32000/attn-l16-modern reached 0.9443 with 9,598,784 at rate 0.002. Lower minus higher by seed: +0.0065, +0.0028, +0.0065. sharing-attention-alone-costs-loss-at-equal-compute-at-sixteen-modules went from open to refuted.

7 runs, 9.2 GPU-hours of training against an estimate of 9.3; ledger rows written: `32000/l16-modern`, `8000/l16-modern`.

In plain words: at sixteen modules the model that shares attention is not paying for the weights it drops; it ends below the unshared model that computes the same. The unshared modern model of sixteen modules at width 256 stores 12,756,800 weights and reaches 0.9496 at rate 0.001 (0.9507, 0.9483, 0.9497). The same sixteen modules sharing four attention chunks store 9,598,784, 24.8% fewer, and reach 0.9443 at rate 0.002 (0.9442, 0.9455, 0.9432). Unshared minus shared by seed: +0.0065, +0.0028, +0.0065, so the hypothesis that sharing costs loss at equal compute is refuted at this depth: the shared model is lower at every seed. The held-out loss agrees: 0.9475, 0.9482 and 0.9475 against 0.9424, 0.9441 and 0.9413, +0.0051, +0.0041 and +0.0062. At eight modules three seeds did not separate the two. The same unshared runs sit level with the twelve whole chunks of round 22 (0.9489; 0.9491, 0.9471, 0.9506): unshared minus whole chunks +0.0016, +0.0012, -0.0009, no side, which is now in the ledger as its own hypothesis, computed from runs that exist. So at sixteen modules cycling whole layers saves a quarter of the weights at no loss shown, and sharing attention alone saves the same quarter and ends lower than both on validation loss. What the round does not show. One budget: at 32,000 steps of 64 windows of 256 bytes a run draws 524 million bytes from a training text of 90 million, about six times its length, so a model with fewer free weights may be ahead here because it fits the training text less closely, an effect that more data or a regulariser on the unshared model could remove; no cell here tests that. One rate sweep: the unshared cell ran its long budget at 0.001 and 0.002 on seed 0 (0.9507, 0.9534) and chose the lower, the bottom of the rates it ran, with 0.0005 untried at the long budget (at 8,000 steps 0.0005 was its worst). One size, one dataset, three seeds. The unshared cell trained inside the card's memory, 3,739 MiB at its peak. 7 runs, 9.2 GPU-hours against an estimate of 9.3; no run was lost.

### Round 26: one-attention-chunk-for-every-module-beats-a-shallower-model

one-attention-chunk-for-every-module-beats-a-shallower-model (priority 3) is the highest-priority open hypothesis with an unfinished comparison that fits 10 GPU-hours; the cheapest is 32000/attn-c1 against 32000/plain-l6, estimated at 4.8 GPU-hours. Passed over: sharing-attention-alone-beats-sharing-whole-modules-at-twelve-modules (priority 2, 20.1 GPU-hours).

32000/attn-c1 reached 0.9999 nats per byte with 4,673,280 stored weights at rate 0.002; 32000/plain-l6 reached 1.0019 with 4,935,936 at rate 0.002. Lower minus higher by seed: -0.0053, -0.0004, -0.0003. No status changed.

8 runs, 3.6 GPU-hours of training against an estimate of 4.8; ledger rows written: `32000/attn-c1`, `8000/attn-c1`.

In plain words: in the classic architecture, one attention chunk for all eight modules is not shown to beat a plain model of six modules. Eight classic modules that all use one attention chunk and own their feed-forward weights reach 0.9999 at rate 0.002 (0.9990, 0.9998, 1.0008) with 4,673,280 stored weights; the plain six-module model, which stores 5.6% more (4,935,936) and computes three quarters as much, reaches 1.0019 (1.0043, 1.0002, 1.0011). One chunk minus six modules by seed: -0.0053, -0.0004, -0.0003. It is lower at every seed, but at two of the three by less than either cell's seed spread (0.0009 and 0.0022), so by the ledger's rule the hypothesis stays open and no status changed. The plain six-module runs carry no held-out loss, so there is none to set beside it. The one-chunk cell ran its long budget at 0.001, 0.002 and 0.004 on seed 0 (1.0275, 0.9990, 1.0024) and chose the middle one. Beside the modern architecture's one-chunk cell (0.9932 at 4,602,016 weights) the classic one is 0.0067 higher on average. 8 runs, 3.6 GPU-hours against an estimate of 4.8; no run was lost.

### Round 27: the-unshared-sixteen-module-model-had-its-best-learning-rate

the-unshared-sixteen-module-model-had-its-best-learning-rate (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 3 GPU-hours; the cheapest is 32000/l16-modern at rate 0.001 against 32000/l16-modern at rate 0.0005, estimated at 1.9 GPU-hours.

32000/l16-modern reached 0.9507 nats per byte with 12,756,800 stored weights at rate 0.001; 32000/l16-modern reached 0.9516 with 12,756,800 at rate 0.0005. Lower minus higher by seed (seed 0 alone): -0.0009. the-unshared-sixteen-module-model-had-its-best-learning-rate went from open to supported.

1 runs, 2.3 GPU-hours of training against an estimate of 1.9; ledger rows written: `32000/l16-modern`.

In plain words: at seed 0 the unshared sixteen-module model does no better at the rate below the two its sweep ran. At rate 0.0005 it ends at 0.9516 on validation loss and 0.9521 on the held-out loss, against 0.9507 and 0.9475 at rate 0.001, the rate its three seeds ran at: no lower on either, the validation difference of 0.0009 being inside the cell's seed spread of 0.0012. So round 25 stands as it was read: the model sharing four attention chunks ends below the unshared model at every seed. This is one run at one seed; it closes the doubt the way a rate sweep does and measures nothing else.

### Round 28: the-whole-chunk-arm-at-sixteen-modules-had-its-best-learning-rate

the-whole-chunk-arm-at-sixteen-modules-had-its-best-learning-rate (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 3 GPU-hours; the cheapest is 32000/both-c12-l16-modern at rate 0.002 against 32000/both-c12-l16-modern at rate 0.004, estimated at 2.3 GPU-hours.

32000/both-c12-l16-modern reached 0.9491 nats per byte with 9,602,544 stored weights at rate 0.002; 32000/both-c12-l16-modern reached 0.9499 with 9,602,544 at rate 0.004. Lower minus higher by seed (seed 0 alone): -0.0008. the-whole-chunk-arm-at-sixteen-modules-had-its-best-learning-rate went from open to supported.

1 runs, 2.8 GPU-hours of training against an estimate of 2.3; ledger rows written: `32000/both-c12-l16-modern`.

In plain words: at seed 0 the whole-chunk arm does no better on validation loss at the rate above the two its sweep ran. Twelve whole chunks at rate 0.004 end at 0.9499 on validation loss against 0.9491 at rate 0.002, the rate its three seeds ran at; on the held-out loss the new run is 0.0008 lower (0.9453 against 0.9461). Both differences are inside the cell's seed spread (0.0018 on validation loss, 0.0031 held out), and at either rate the cell's seed 0 stays above the attention-only model's seed 0 (0.9442 on validation, 0.9424 held out). Rates here are chosen on validation loss at seed 0, so the arm keeps rate 0.002 and round 22 stands as it was read. The rate was not completed to three seeds: by the ledger's rule a one-seed rate doubt closes when the untried rate is no lower at that seed on validation loss, and the run did not move the cell. One seed does not say which of the two rates is the better; completing rate 0.004 stays an edit anyone can make, at about 5.6 GPU-hours for the two seeds.

### Round 29: sharing-attention-alone-beats-sharing-whole-modules-at-twelve-modules

sharing-attention-alone-beats-sharing-whole-modules-at-twelve-modules (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 30 GPU-hours; the cheapest is 32000/attn-c3-l12-modern against 32000/both-c9-l12-modern, estimated at 20.1 GPU-hours.

32000/attn-c3-l12-modern reached 0.9585 nats per byte with 7,231,984 stored weights at rate 0.002; 32000/both-c9-l12-modern reached 0.9617 with 7,234,804 at rate 0.002. Lower minus higher by seed: -0.0033, -0.0047, -0.0017. sharing-attention-alone-beats-sharing-whole-modules-at-twelve-modules went from open to supported.

14 runs, 23.3 GPU-hours of training against an estimate of 20.1; ledger rows written: `32000/attn-c3-l12-modern`, `32000/both-c9-l12-modern`, `8000/attn-c3-l12-modern`, `8000/both-c9-l12-modern`.

In plain words: at twelve modules, as at sixteen, sharing attention alone ends below cycling whole layers at equal stored weights and equal compute. Twelve modern modules sharing three attention chunks reach 0.9585 at rate 0.002 (0.9588, 0.9573, 0.9594) with 7,231,984 stored weights; twelve cycling through nine whole chunks reach 0.9617 at rate 0.002 (0.9621, 0.9620, 0.9611) with 7,234,804. Attention-only minus whole by seed: -0.0033, -0.0047, -0.0017 on validation loss and -0.0017, -0.0031, -0.0023 on the held-out loss (0.9549, 0.9543, 0.9540 against 0.9566, 0.9574, 0.9563), lower at every seed on both. The mean margin, 0.0032, is about the size of the one at eight modules (0.0034, where one seed of three disagreed) and smaller than at sixteen (0.0046), so the comparison holds at twelve and at sixteen modules, and at two seeds of three at eight, without a margin that grows steadily with depth. Both cells' sweeps ran rates 0.001 and 0.002 on seed 0 and chose 0.002, the higher, so 0.004 is untried for either; at sixteen modules that rate was worse for the attention-only cell and no better on validation loss for the whole chunks. Training took 2,925,831,168 bytes of GPU memory for the attention-only cell and 2,941,169,152 for the whole-chunk cell, inside the 8 GB card. No unshared twelve-module model has runs.

### Round 30: sharing-attention-alone-beats-the-unshared-model-at-sixteen-modules-with-four-times-the-steps

sharing-attention-alone-beats-the-unshared-model-at-sixteen-modules-with-four-times-the-steps (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 80 GPU-hours; the cheapest is 128000/attn-l16-modern at rate 0.002 against 128000/l16-modern at rate 0.001, estimated at 45.9 GPU-hours.

128000/attn-l16-modern reached 0.9207 nats per byte with 9,598,784 stored weights at rate 0.002; 128000/l16-modern reached 0.9300 with 12,756,800 at rate 0.001. Lower minus higher by seed: -0.0108, -0.0073, -0.0099. sharing-attention-alone-beats-the-unshared-model-at-sixteen-modules-with-four-times-the-steps went from open to supported.

6 runs, 63.7 GPU-hours of training against an estimate of 45.9; ledger rows written: `128000/attn-l16-modern`, `128000/l16-modern`.

In plain words: with four times the steps the shared model's lead over the unshared model did not close; it grew. Sixteen modern modules sharing four attention chunks reach 0.9207 at 128,000 steps (0.9202, 0.9205, 0.9214) with 9,598,784 stored weights at rate 0.002; the unshared sixteen-module model reaches 0.9300 (0.9310, 0.9278, 0.9313) with 12,756,800 at rate 0.001. Shared minus unshared by seed: -0.0108, -0.0073, -0.0099 on validation loss and -0.0137, -0.0082, -0.0142 on the held-out loss (0.9202, 0.9201, 0.9196 against 0.9339, 0.9283, 0.9338); at 32,000 steps the validation differences were -0.0065, -0.0028, -0.0065. Of the outcomes written before the runs: (a), the gap closing, is ruled out. Between (b) and (c) the rule gives (b) with a doubt: every unshared run ends below its 32,000-step run, but the last value of the validation curve is more than 0.003 above its lowest in the unshared model at every seed (0.0041, 0.0031, 0.0065) and in the shared model at one (0.0022, 0.0025, 0.0049), so the upturn is not the unshared model's alone, and that test reads a single point of a curve whose last eight values span 0.003 to 0.005. Averaged over 8,000 steps, a reading made after the runs, over its last 16,000 steps the unshared model's curve rises by 0.0017 at one seed, is level at one and falls by 0.0010 at one, and the shared model's still falls at every seed. So the lead is not the unshared model's slow start, and whether it is the shared model fitting a small text less closely is not settled. The rates are those chosen at 32,000 steps; no sweep ran at this budget. Two attempts at the shared model's seed 0 were stopped from outside partway (at steps 7,500 and 9,500) and that run was trained again from the start; the round's GPU-hours count finished runs only.

### Round 31: the-unshared-sixteen-module-model-had-its-best-learning-rate-at-128000-steps

the-unshared-sixteen-module-model-had-its-best-learning-rate-at-128000-steps (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 15 GPU-hours; the cheapest is 128000/l16-modern at rate 0.001 against 128000/l16-modern at rate 0.0005, estimated at 7.5 GPU-hours. Passed over: sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-with-four-times-the-steps (priority 2, 27.3 GPU-hours).

128000/l16-modern reached 0.9310 nats per byte with 12,756,800 stored weights at rate 0.001; 128000/l16-modern reached 0.9462 with 12,756,800 at rate 0.0005. Lower minus higher by seed (seed 0 alone): -0.0152. No status changed.

1 runs, 11.4 GPU-hours of training against an estimate of 7.5; ledger rows written: `128000/l16-modern`.

### Round 32: the-unshared-sixteen-module-model-had-its-best-learning-rate-at-128000-steps

the-unshared-sixteen-module-model-had-its-best-learning-rate-at-128000-steps (priority 2) is the highest-priority open hypothesis with an unfinished comparison that fits 15 GPU-hours; the cheapest is 128000/l16-modern at rate 0.001 against 128000/l16-modern at rate 0.002, estimated at 7.5 GPU-hours. Passed over: sharing-attention-alone-beats-sharing-whole-modules-at-sixteen-modules-with-four-times-the-steps (priority 2, 27.3 GPU-hours).

128000/l16-modern reached 0.9310 nats per byte with 12,756,800 stored weights at rate 0.001; 128000/l16-modern reached 0.9236 with 12,756,800 at rate 0.002. Lower minus higher by seed (seed 0 alone): +0.0074. No status changed.

1 runs, 6.9 GPU-hours of training against an estimate of 7.5; ledger rows written: `128000/l16-modern`.

One earlier attempt stopped after the log reached step 11,000. Its estimated 0.74 GPU-hours are outside the completed run's time.

### Round 33: sharing-attention-still-leads-at-the-best-unshared-rate-on-seed-zero

sharing-attention-still-leads-at-the-best-unshared-rate-on-seed-zero (priority 1) is the highest-priority open hypothesis with an unfinished comparison that fits 25 GPU-hours; the cheapest is 128000/attn-l16-modern at rate 0.002 against 128000/l16-modern at rate 0.002, estimated at 13.8 GPU-hours.

128000/attn-l16-modern reached 0.9207 nats per byte with 9,598,784 stored weights at rate 0.002; 128000/l16-modern reached 0.9228 with 12,756,800 at rate 0.002. Lower minus higher by seed: -0.0034, +0.0011, -0.0041. No status changed.

2 runs, 23.7 GPU-hours of training against an estimate of 13.8; ledger rows written: `128000/l16-modern`.

The unshared model wins seed 1 on both losses. The mean validation gap of 0.0021 is within the unshared model's seed spread of 0.0031. Four partial attempts at seed 1 lost about 7.5 GPU-hours outside the finished runs. Three were interrupted during GPU checkpoint or restore, including a restore with too little free memory, and one by a system restart. These interruptions provide no evidence about the model.

### Round 34: the-whole-chunk-arm-keeps-rate-0.002-at-128000-steps

the-whole-chunk-arm-keeps-rate-0.002-at-128000-steps (priority 0) is the highest-priority open hypothesis with an unfinished comparison that fits 27 GPU-hours; the cheapest is 128000/both-c12-l16-modern at rate 0.002 against 128000/both-c12-l16-modern at rate 0.001, estimated at 18.2 GPU-hours.

128000/both-c12-l16-modern reached 0.9223 nats per byte with 9,602,544 stored weights at rate 0.002; 128000/both-c12-l16-modern reached 0.9271 with 9,602,544 at rate 0.001. Lower minus higher by seed (seed 0 alone): -0.0048. No status changed.

2 runs, 22.9 GPU-hours of training against an estimate of 18.2; ledger rows written: `128000/both-c12-l16-modern`.

On seed 0, cycling at 0.002 beat 0.001 on both losses. Five interrupted attempts cost an estimated 29.5 GPU-hours beyond the completed runs. The remaining 7.57 hours would not cover another run at the fastest observed full-run time of 8.95 hours. The 0.004 screen and seeds 1 and 2 remain missing.

### Round 35: the-whole-chunk-arm-keeps-rate-0.002-at-128000-steps

the-whole-chunk-arm-keeps-rate-0.002-at-128000-steps (priority 0) is the highest-priority open hypothesis with an unfinished comparison that fits 90 GPU-hours; the cheapest is 128000/both-c12-l16-modern at rate 0.002 against 128000/both-c12-l16-modern at rate 0.004, estimated at 9.0 GPU-hours.

128000/both-c12-l16-modern reached 0.9223 nats per byte with 9,602,544 stored weights at rate 0.002; 128000/both-c12-l16-modern reached 0.9282 with 9,602,544 at rate 0.004. Lower minus higher by seed (seed 0 alone): -0.0059. the-whole-chunk-arm-keeps-rate-0.002-at-128000-steps went from open to supported.

1 runs, 17.4 GPU-hours of training against an estimate of 9; ledger rows written: `128000/both-c12-l16-modern`.

On seed 0 at 128,000 steps, cycling at 0.002 has the lowest validation and held-out losses of the three rates. Four interruptions cost 0.106 GPU-hours in addition to 17.399 hours of retained training. The attention screen still lacks 0.001 and 0.004.

### The modern cells beside the classic architecture

Each cell of the modern architecture that has three seeds at the long budget, beside the
same cell in the classic architecture where that cell has runs. A plain model narrowed in
width alone that has no classic twin is set beside the classic narrower plain curve read at
its stored weights, interpolated seed by seed as the gaps below are. One cell does not store
the same weights in both architectures: the modern one has no position table, its norms have
no bias, and its feed-forward hidden width is rounded down. Each cell is at its own chosen
learning rate.

| cell | stored weights | mean loss | classic counterpart | its stored weights | its mean loss | cell minus classic, by seed | mean |
|---|---|---|---|---|---|---|---|
| `32000/attn-c1-modern` | 4,602,016 | 0.9932 | `32000/attn-c1` | 4,673,280 | 0.9999 | -0.0068, -0.0075, -0.0057 | -0.0067 |
| `32000/attn-c2-modern` | 4,865,184 | 0.9814 | `32000/attn-c2` | 4,936,448 | 0.9913 | -0.0083, -0.0105, -0.0110 | -0.0099 |
| `32000/attn-c3-l12-modern` | 7,231,984 | 0.9585 | none with runs |  |  |  |  |
| `32000/attn-l16-modern` | 9,598,784 | 0.9443 | none with runs |  |  |  |  |
| `32000/attn-movable-c2-modern` | 4,865,184 | 0.9815 | none with runs |  |  |  |  |
| `32000/both-c12-l16-modern` | 9,602,544 | 0.9489 | none with runs |  |  |  |  |
| `32000/both-c6-modern` | 4,867,064 | 0.9847 | none with runs |  |  |  |  |
| `32000/both-c9-l12-modern` | 7,234,804 | 0.9617 | none with runs |  |  |  |  |
| `32000/both-drawn-d1-modern` | 3,289,936 | 1.0208 | none with runs |  |  |  |  |
| `32000/both-drawn-d2-modern` | 3,289,936 | 1.0125 | none with runs |  |  |  |  |
| `32000/both-drawn-d3-modern` | 3,289,936 | 1.0030 | none with runs |  |  |  |  |
| `32000/both-drawn-d4-modern` | 3,289,936 | 1.0011 | none with runs |  |  |  |  |
| `32000/both-ends-modern` | 3,289,936 | 1.0157 | none with runs |  |  |  |  |
| `32000/both-modern` | 3,289,936 | 1.0012 | `32000/both` | 3,360,512 | 1.0134 | -0.0133, -0.0092, -0.0142 | -0.0122 |
| `32000/l16-modern` | 12,756,800 | 0.9496 | none with runs |  |  |  |  |
| `32000/modern` | 6,444,192 | 0.9819 | `32000/full` | 6,515,456 | 0.9833 | +0.0016, -0.0016, -0.0043 | -0.0014 |
| `32000/plain-l4-modern` | 3,287,888 | 1.0403 | `32000/plain-l4` | 3,356,416 | 1.0320 | +0.0097, +0.0132, +0.0020 | +0.0083 |
| `32000/plain-w184-modern` | 3,360,024 | 1.0133 | the narrower plain curve, read at the same stored weights | 3,360,024 | 1.0214 | -0.0097, -0.0088, -0.0058 | -0.0081 |
| `32000/plain-w224-modern` | 4,952,368 | 0.9946 | `32000/plain-w224` | 5,012,928 | 0.9980 | -0.0009, -0.0071, -0.0021 | -0.0034 |

In the modern architecture the shared model reads 0.012 lower than its classic counterpart
and the narrowed plain model 0.008 lower, the full plain model reads level with its own
(0.001 lower, with seeds on both sides), and the plain model of four modules reads 0.008
higher. That cell is above its classic twin at every seed, by 0.002 to 0.013, and its seeds
have a standard deviation of 0.007, the widest of the four modern cells. The two plain
cells that move differ in depth and width at once (four modules at width 256, eight at width 184), and
no run varies one without the other or changes one part of the modern design at a time, so
the table shows where the modern plain model reads worse and not why. What it changes is the
size of the gain from sharing: the shared model's margin over the plain model of four
modules, 0.039, is about three times its margin over the narrowed one, 0.012.

### GPU memory

Peak GPU memory occupied by tensors above baseline while a cell runs, measured by
`python -m weightbank.memory` on freshly initialised weights and random bytes: the weights
alone as 32-bit floats; one forward pass at inference over 1 window of 256 bytes and over
the 256 windows of a validation batch, with nothing kept for gradients; and three training
steps of 64 windows, with the gradients and the optimizer's two moments per weight. Every
peak includes the weights. The measurement excludes the CUDA context and the 95 MiB
of text a training run also keeps on the GPU.

| cell | in plain words | stored weights | weights alone, MiB | inference, 1 window, MiB | inference, 256 windows, MiB | training, 64 windows, MiB |
|---|---|---|---|---|---|---|
| `attn-c1-modern` | attention shared, fixed map, 1 chunk, modern architecture | 4,602,016 | 18 | 28 | 503 | 1,893 |
| `attn-c2-modern` | attention shared, fixed map, 2 chunks, modern architecture | 4,865,184 | 19 | 29 | 507 | 1,897 |
| `attn-c3-l12-modern` | attention shared, fixed map, 3 chunks, 12 modules, modern architecture | 7,231,984 | 28 | 43 | 528 | 2,790 |
| `attn-l16-modern` | attention shared, fixed map, 4 chunks, 16 modules, modern architecture | 9,598,784 | 37 | 56 | 552 | 3,691 |
| `both-c12-l16-modern` | attention and feed-forward shared, fixed map, 12 chunks, 16 modules, modern architecture | 9,602,544 | 37 | 57 | 646 | 3,713 |
| `both-c6-modern` | attention and feed-forward shared, fixed map, 6 chunks, modern architecture | 4,867,064 | 19 | 30 | 534 | 1,903 |
| `both-c9-l12-modern` | attention and feed-forward shared, fixed map, 9 chunks, 12 modules, modern architecture | 7,234,804 | 28 | 43 | 584 | 2,805 |
| `both-modern` | attention and feed-forward shared, fixed map, 4 chunks, modern architecture | 3,289,936 | 13 | 20 | 508 | 1,879 |
| `l16-modern` | nothing shared, 16 modules, modern architecture | 12,756,800 | 49 | 74 | 543 | 3,739 |
| `modern` | nothing shared, modern architecture | 6,444,192 | 25 | 38 | 507 | 1,916 |
| `plain-l4-modern` | nothing shared, 4 modules, modern architecture | 3,287,888 | 13 | 20 | 488 | 1,013 |
| `plain-w184-modern` | nothing shared, width 184, modern architecture | 3,360,024 | 13 | 23 | 989 | 1,966 |
| `plain-w224-modern` | nothing shared, width 224, modern architecture | 4,952,368 | 19 | 30 | 440 | 1,674 |

At inference the shared model saves the weights it does not store and nothing else. Its weights take 13
MiB against the full plain model's 25. A pass over one window peaks 8 MiB above the weights
for the shared model and 14 MiB above them for the plain one; a 16-bit copy of the weights
would take 6 and 12 of those, and the pass runs as validation does, under 16-bit autocast
over 32-bit weights. Over 256 windows the activations are
nearly all of the peak and the two models are level, at 508 and 507 MiB. In training the
plain model's 37 MiB more is three further copies of its 12 MiB of extra weights, a
gradient and two optimizer moments. The plain model of four modules computes half as much
and trains in about half the memory. The model narrowed to width 184 peaks at 989 MiB over
256 windows, more than the full-width model. A one-off probe of plain modern models of
eight modules at seven widths, measured the same way and not kept in `runs/memory.json`,
peaks at 309, 373, 440 and 507 MiB at widths 160, 192, 224 and 256, whose four heads each
have a multiple of 8 dimensions, and at 968, 989 and 1,027 MiB at widths 176, 184 and 200,
whose heads do not. The probe shows where the larger peak falls and not what causes it.

### Fixed maps: the mod map, maps drawn at random, and own ends

A fixed map says which chunk each module computes with, for the whole run and for every
token. The mod map sends module i to chunk i mod N. The map with own ends gives the first
module and the last a chunk each that no other module uses and cycles the modules between
them through the remaining chunks: 0 1 2 1 2 1 2 3 for eight modules over four chunks. A drawn map is drawn before training
from a random generator seeded with the draw's number alone, so one draw is one map at
every training seed, and the training seed still sets the initial weights and the batches.
Each module's chunk is drawn uniformly and independently; a draw that leaves a chunk unused
is thrown away whole and drawn again, so a drawn map always uses the whole bank and stores
exactly the weights of the mod map. An unused chunk therefore never arises and never has to
be counted: a map that left one out would be a smaller bank, which the `chunks` axis
already covers. A drawn map may put neighbouring modules on one chunk and may load the
chunks unevenly. Which chunk is called 0 means nothing, so the table numbers each map's
chunks in order of first use; two draws that give the same row are the same map. A map
other than the mod map trains at the mod map's learning rate, so that the map is the only
thing that differs.

| cell | chunk of each module, first to last | modules on each chunk | neighbouring modules on one chunk | seed 0 | seed 1 | seed 2 | mean | seed sd | minus the mod map, by seed | mean difference |
|---|---|---|---|---|---|---|---|---|---|---|
| `32000/both-modern` | 0 1 2 3 0 1 2 3 | 2 2 2 2 | 0 | 0.9989 | 1.0044 | 1.0003 | 1.0012 | 0.0029 |  |  |
| `32000/both-drawn-d1-modern` | 0 1 1 2 2 2 3 1 | 1 3 3 1 | 3 | 1.0199 | 1.0219 | 1.0206 | 1.0208 | 0.0010 | +0.0210, +0.0175, +0.0203 | +0.0196 |
| `32000/both-drawn-d2-modern` | 0 0 1 1 0 2 2 3 | 3 2 2 1 | 3 | 1.0124 | 1.0143 | 1.0107 | 1.0125 | 0.0018 | +0.0135, +0.0099, +0.0104 | +0.0113 |
| `32000/both-drawn-d3-modern` | 0 1 2 1 1 0 0 3 | 3 3 1 1 | 2 | 1.0040 | 1.0014 | 1.0036 | 1.0030 | 0.0014 | +0.0051, -0.0030, +0.0033 | +0.0018 |
| `32000/both-drawn-d4-modern` | 0 1 2 3 1 1 1 0 | 2 4 1 1 | 2 | 1.0004 | 1.0014 | 1.0014 | 1.0011 | 0.0006 | +0.0015, -0.0030, +0.0011 | -0.0001 |
| `32000/both-ends-modern` | 0 1 2 1 2 1 2 3 | 1 3 3 1 | 0 | 1.0167 | 1.0168 | 1.0135 | 1.0157 | 0.0019 | +0.0178, +0.0124, +0.0132 | +0.0145 |

Beside `32000/both-modern`: 6 distinct maps were trained, the mod map among them. Their mean losses run from 1.0011 to 1.0208, a standard deviation across maps of 0.0084 (0.0088, 0.0088, 0.0080 at training seeds 0, 1, 2 taken one at a time). Across the 3 training seeds of one map the standard deviation is 0.0016 on average, from 0.0006 to 0.0029.

A movable map is the one map here that training can change. It starts as the mod map and
keeps a score for every module and chunk: 2 for the module's mod-map chunk and nothing
for the others. Every module computes with its highest-scoring chunk, whole and for every
token, so at the first step the model is the mod-map model. The scores are trained with the
rest of the model. What trains a score is a first-order signal: with two chunks, the slope
of the loss along a small blend of the module's weights toward the other chunk, whose sign
the optimizer follows more than its size. It reaches the scores through a
term added to the module's output that is exactly zero in value, built from the chunks'
weights held constant, so it changes no output and no chunk's gradient. The scores take no
weight decay, which would wear the starting lead down with no evidence against the map, and
are left out of gradient clipping, so they do not change how far any other weight's
gradient is clipped. Until the map first moves the model therefore trains exactly as the mod-map model,
bit for bit, which a test holds it to. A map moves when a module's score for another chunk
overtakes its own (an exact tie goes to the lower-numbered chunk), and it can move back. A trained map is a chunk number per module, so the
scores are not counted as stored weights and the cell stores exactly what the mod map
stores; it trains at the mod map's learning rate. Nothing in this prevents a map that has
moved from ending worse than the mod map, and the signal is a slope, not a measurement of
what the swap would do. Nor does anything keep the modules from gathering on one chunk,
which would leave a stored chunk unused. The per-token picks above are a different thing, a
chunk chosen for each token; `frozen` turns such a pick into one map after a quarter of
training, a map learned from scratch, not from the mod map. Each run records every move and,
every 500 steps, the lead of each module's mod-map chunk over its best other chunk.

| cell | seed | loss | the mod map kept fixed | movable minus fixed | moves of the map | moves by module, with the first and last step | chunk of each module at the end, first to last | lowest lead of a module's mod-map chunk at any logged step (starts at 2; below 0 it has moved) | leads at the end, lowest to highest |
|---|---|---|---|---|---|---|---|---|---|
| `32000/attn-movable-c2-modern` | 0 | 0.9815 | 0.9814 | +0.0001 | 1075 | module 1: 312 moves, steps 3,219 to 22,328; module 2: 423 moves, steps 4,527 to 31,122; module 3: 340 moves, steps 8,194 to 31,960 | 0 0 0 1 0 1 0 1 | -0.25 | -0.00 to 6.94 |
| `32000/attn-movable-c2-modern` | 1 | 0.9815 | 0.9814 | +0.0001 | 797 | module 1: 306 moves, steps 3,381 to 23,297; module 2: 195 moves, steps 4,948 to 24,242; module 3: 296 moves, steps 10,978 to 31,680 | 0 0 0 1 0 1 0 1 | -0.24 | -0.02 to 7.30 |
| `32000/attn-movable-c2-modern` | 2 | 0.9816 | 0.9813 | +0.0003 | 891 | module 1: 354 moves, steps 3,628 to 25,069; module 2: 197 moves, steps 4,414 to 28,165; module 3: 340 moves, steps 8,510 to 31,871 | 0 0 0 1 0 1 0 1 | -0.44 | -0.01 to 7.26 |

Round 23 trained it: eight modern modules sharing two attention chunks, against the same
cell with the mod map kept fixed. The map moved at every seed and the loss did not: 0.9815
(0.9815, 0.9815, 0.9816) against 0.9814 (0.9814, 0.9814, 0.9813), movable minus fixed
+0.0001, +0.0001 and +0.0003. Both cells' seeds lie within 0.0001 of their means, so by the
ledger's rule `a-map-training-can-reorder-from-the-mod-map-beats-the-mod-map` is refuted;
in size the two are level, and on the held-out loss neither is ahead (+0.0015, -0.0002,
-0.0008). The moves were the same in kind at every seed. The leads of the first two modules,
2 at the start, fell to nothing within the first 5,000 steps and the third module's by step
11,000. The second module then preferred the first module's chunk outright for some
thousands of steps before coming back to a tie, and the three modules crossed the tie back
and forth 1,075, 797 and 891 times in the three runs, the first module until about step
22,000 to 25,000 and the third to the end. The second module spent 83% to 84% of
training on the first module's chunk, the first module 10% to 13% on the other chunk, the
third under 1%, and every run ended on the map 0 0 0 1 0 1 0 1 where the mod map is
0 1 0 1 0 1 0 1. The fourth module's lead fell slowly without reaching nothing, and the
last four modules' leads grew to between 2.9 and 7.3. So the signal moves the early
modules and holds the last four to the mod map, and a model whose first three modules
compute with one attention chunk for 70% to 73% of training ends at the mod map's loss. Whether the map it
settled near is the better or the worse map when fixed from the first step is not trained
here, and neither is a different starting lead or a rule against crossing back.

At this learning rate the map matters, and by more than the training seed does: the six
maps' means, the mod map's among them, have a standard deviation of 0.0084, against 0.0016
on average across the three seeds of one map (0.0087 and 0.0015 over the mod map and the
four drawn maps alone). The hypothesis that the mod map beats a map
drawn at random stays open by its own rule, because two of the four drawn maps are not
separated from it. Draws 1 and 2 are worse than the mod map at every seed, by 0.020 and
0.011. Draws 3 and 4 are level with it, 0.002 above and 0.0001 below on average; each is
below it at seed 1 alone, the mod map's own worst seed. No drawn map is separated from the
mod map on the better side. The two that lose each put three pairs of neighbouring modules on one chunk, and the
two that are level put two; the mod map puts none. Four draws cannot separate that from the
other ways the maps differ, such as how unevenly they load the chunks (draw 4 puts four
modules on one chunk and is level) or which modules share with the first and the last. Nor
do they separate the map from the learning rate: every map trained at the rate chosen for
the mod map, and a map that loses might lose less at a rate of its own. Draw 4 is the one
draw whose first attempt left a chunk unused and was drawn again. Four draws are a small
sample of the 1,701 distinct ways eight modules can use all of four chunks. The map with own ends, 0 1 2 1 2 1 2 3, is worse than the mod map at every seed, by
0.018, 0.012 and 0.013: 1.0157 against 1.0012, so `own-ends-beat-the-all-shared-map` is
refuted. At equal stored weights own ends leave two chunks for the six modules between
them, each used three times, and no neighbouring modules share a chunk, so what it loses
by is not the neighbour count the drawn maps suggested. This is not a test of the vendor's
model named in the reading, whose own ends are layers added around a loop at a far larger
size; it says only that in this model, with the bank held at four chunks, taking two of
them for the ends costs more than it returns. Sixteen modules
over the same four chunks, where a drawn map can differ from the mod map in more places, is
in the ledger as an open hypothesis (`the-map-matters-more-with-more-modules`). Five runs
of its mod-map cell are in the tables, the three short runs and two of the long sweep, and
its comparison is unfinished.

### Every cell

One row per cell and budget, from the run files; the rate, mean and seed spread are filled
where three seeds share a rate.

| cell | shared | pick | draw | chunks | rank | modules | width | steps | architecture | start | stored weights | learning rate | mean loss | seed sd | runs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `128000/attn-l16-modern` | attn | fixed | 0 | 4 | 0 | 16 | 256 | 128000 | modern | scratch | 9,598,784 | 0.002 | 0.9207 | 0.0006 | 3 |
| `128000/both-c12-l16-modern` | both | fixed | 0 | 12 | 0 | 16 | 256 | 128000 | modern | scratch | 9,602,544 |  |  |  | 3 |
| `128000/l16-modern` | none | fixed | 0 | 4 | 0 | 16 | 256 | 128000 | modern | scratch | 12,756,800 | 0.002 | 0.9228 | 0.0031 | 7 |
| `32000/attn-c1` | attn | fixed | 0 | 1 | 0 | 8 | 256 | 32000 | classic | scratch | 4,673,280 | 0.002 | 0.9999 | 0.0009 | 5 |
| `32000/attn-c1-modern` | attn | fixed | 0 | 1 | 0 | 8 | 256 | 32000 | modern | scratch | 4,602,016 | 0.002 | 0.9932 | 0.0016 | 4 |
| `32000/attn-c2` | attn | fixed | 0 | 2 | 0 | 8 | 256 | 32000 | classic | scratch | 4,936,448 | 0.002 | 0.9913 | 0.0014 | 5 |
| `32000/attn-c2-modern` | attn | fixed | 0 | 2 | 0 | 8 | 256 | 32000 | modern | scratch | 4,865,184 | 0.001 | 0.9814 | 0.0001 | 4 |
| `32000/attn-c3-l12-modern` | attn | fixed | 0 | 3 | 0 | 12 | 256 | 32000 | modern | scratch | 7,231,984 | 0.002 | 0.9585 | 0.0011 | 4 |
| `32000/attn-l16-modern` | attn | fixed | 0 | 4 | 0 | 16 | 256 | 32000 | modern | scratch | 9,598,784 | 0.002 | 0.9443 | 0.0012 | 5 |
| `32000/attn` | attn | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 5,462,784 | 0.002 | 0.9877 | 0.0003 | 5 |
| `32000/attn-movable-c2-modern` | attn | movable | 0 | 2 | 0 | 8 | 256 | 32000 | modern | scratch | 4,865,184 | 0.001 | 0.9815 | 0.0001 | 3 |
| `32000/attn-routed` | attn | routed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 5,480,004 | 0.002 | 1.0137 | 0.0032 | 4 |
| `32000/both-c1` | both | fixed | 0 | 1 | 0 | 8 | 256 | 32000 | classic | scratch | 994,304 | 0.002 | 1.1177 | 0.0008 | 5 |
| `32000/both-c1-r24` | both | fixed | 0 | 1 | 24 | 8 | 256 | 32000 | classic | scratch | 1,780,736 | 0.002 | 1.0649 | 0.0008 | 5 |
| `32000/both-c12-l16-modern` | both | fixed | 0 | 12 | 0 | 16 | 256 | 32000 | modern | scratch | 9,602,544 | 0.002 | 0.9489 | 0.0018 | 5 |
| `32000/both-c2` | both | fixed | 0 | 2 | 0 | 8 | 256 | 32000 | classic | scratch | 1,783,040 | 0.001 | 1.0583 | 0.0039 | 5 |
| `32000/both-c6-modern` | both | fixed | 0 | 6 | 0 | 8 | 256 | 32000 | modern | scratch | 4,867,064 | 0.002 | 0.9847 | 0.0032 | 4 |
| `32000/both-c8` | both | fixed | 0 | 8 | 0 | 8 | 256 | 32000 | classic | scratch | 6,515,456 | 0.002 | 0.9841 | 0.0008 | 3 |
| `32000/both-c9-l12-modern` | both | fixed | 0 | 9 | 0 | 12 | 256 | 32000 | modern | scratch | 7,234,804 | 0.002 | 0.9617 | 0.0006 | 4 |
| `32000/both-drawn-d1-modern` | both | drawn | 1 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 3,289,936 | 0.002 | 1.0208 | 0.0010 | 3 |
| `32000/both-drawn-d2-modern` | both | drawn | 2 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 3,289,936 | 0.002 | 1.0125 | 0.0018 | 3 |
| `32000/both-drawn-d3-modern` | both | drawn | 3 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 3,289,936 | 0.002 | 1.0030 | 0.0014 | 3 |
| `32000/both-drawn-d4-modern` | both | drawn | 4 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 3,289,936 | 0.002 | 1.0011 | 0.0006 | 3 |
| `32000/both-ends-modern` | both | ends | 0 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 3,289,936 | 0.002 | 1.0157 | 0.0019 | 3 |
| `32000/both-fitted` | both | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | fitted | 3,360,512 | 0.004 | 1.0220 | 0.0014 | 6 |
| `32000/both-freed` | both | freed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.002 | 1.0320 | 0.0047 | 4 |
| `32000/both-frozen-picks` | both | frozen | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.002 | 1.0683 | 0.0085 | 4 |
| `32000/both-held` | both | held | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.001 | 1.0346 | 0.0024 | 5 |
| `32000/both-kept` | both | kept | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.002 | 1.0618 | 0.0091 | 5 |
| `32000/both-l16-modern` | both | fixed | 0 | 4 | 0 | 16 | 256 | 32000 | modern | scratch | 3,294,032 |  |  |  | 2 |
| `32000/both` | both | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,360,512 | 0.002 | 1.0134 | 0.0012 | 4 |
| `32000/both-modern` | both | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 3,289,936 | 0.002 | 1.0012 | 0.0029 | 4 |
| `32000/both-routed-argmax` | both | argmax | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.002 | 1.0459 | 0.0021 | 5 |
| `32000/both-routed-keys` | both | keys | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,398,016 | 0.002 | 1.0321 | 0.0022 | 5 |
| `32000/both-routed` | both | routed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.002 | 1.0321 | 0.0013 | 5 |
| `32000/both-stopped-router` | both | stopped | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 3,394,952 | 0.002 | 1.0336 | 0.0026 | 5 |
| `32000/ff` | ff | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 4,413,184 | 0.002 | 1.0044 | 0.0009 | 5 |
| `32000/ff-routed` | ff | routed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 4,430,404 | 0.002 | 1.0090 | 0.0014 | 4 |
| `32000/full` | none | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | classic | scratch | 6,515,456 | 0.002 | 0.9833 | 0.0012 | 5 |
| `32000/l16-modern` | none | fixed | 0 | 4 | 0 | 16 | 256 | 32000 | modern | scratch | 12,756,800 | 0.001 | 0.9496 | 0.0012 | 5 |
| `32000/modern` | none | fixed | 0 | 4 | 0 | 8 | 256 | 32000 | modern | scratch | 6,444,192 | 0.001 | 0.9819 | 0.0022 | 4 |
| `32000/plain-l1` | none | fixed | 0 | 4 | 0 | 1 | 256 | 32000 | classic | scratch | 987,136 | 0.002 | 1.3775 | 0.0013 | 4 |
| `32000/plain-l2` | none | fixed | 0 | 4 | 0 | 2 | 256 | 32000 | classic | scratch | 1,776,896 | 0.002 | 1.1183 | 0.0004 | 4 |
| `32000/plain-l4` | none | fixed | 0 | 4 | 0 | 4 | 256 | 32000 | classic | scratch | 3,356,416 | 0.002 | 1.0320 | 0.0013 | 5 |
| `32000/plain-l4-modern` | none | fixed | 0 | 4 | 0 | 4 | 256 | 32000 | modern | scratch | 3,287,888 | 0.001 | 1.0403 | 0.0069 | 5 |
| `32000/plain-l6` | none | fixed | 0 | 4 | 0 | 6 | 256 | 32000 | classic | scratch | 4,935,936 | 0.002 | 1.0019 | 0.0022 | 5 |
| `32000/plain-w128` | none | fixed | 0 | 4 | 0 | 8 | 128 | 32000 | classic | scratch | 1,684,992 | 0.004 | 1.0779 | 0.0060 | 6 |
| `32000/plain-w160` | none | fixed | 0 | 4 | 0 | 8 | 160 | 32000 | classic | scratch | 2,597,696 | 0.004 | 1.0413 | 0.0017 | 6 |
| `32000/plain-w184-modern` | none | fixed | 0 | 4 | 0 | 8 | 184 | 32000 | modern | scratch | 3,360,024 | 0.001 | 1.0133 | 0.0026 | 5 |
| `32000/plain-w192` | none | fixed | 0 | 4 | 0 | 8 | 192 | 32000 | classic | scratch | 3,707,008 | 0.002 | 1.0138 | 0.0014 | 5 |
| `32000/plain-w224` | none | fixed | 0 | 4 | 0 | 8 | 224 | 32000 | classic | scratch | 5,012,928 | 0.002 | 0.9980 | 0.0038 | 5 |
| `32000/plain-w224-modern` | none | fixed | 0 | 4 | 0 | 8 | 224 | 32000 | modern | scratch | 4,952,368 | 0.0005 | 0.9946 | 0.0008 | 6 |
| `32000/plain-w96` | none | fixed | 0 | 4 | 0 | 8 | 96 | 32000 | classic | scratch | 968,896 | 0.002 | 1.1598 | 0.0010 | 4 |
| `8000/attn-c1` | attn | fixed | 0 | 1 | 0 | 8 | 256 | 8000 | classic | scratch | 4,673,280 |  |  |  | 3 |
| `8000/attn-c1-modern` | attn | fixed | 0 | 1 | 0 | 8 | 256 | 8000 | modern | scratch | 4,602,016 |  |  |  | 3 |
| `8000/attn-c2` | attn | fixed | 0 | 2 | 0 | 8 | 256 | 8000 | classic | scratch | 4,936,448 |  |  |  | 3 |
| `8000/attn-c2-modern` | attn | fixed | 0 | 2 | 0 | 8 | 256 | 8000 | modern | scratch | 4,865,184 |  |  |  | 3 |
| `8000/attn-c3-l12-modern` | attn | fixed | 0 | 3 | 0 | 12 | 256 | 8000 | modern | scratch | 7,231,984 |  |  |  | 3 |
| `8000/attn-l16-modern` | attn | fixed | 0 | 4 | 0 | 16 | 256 | 8000 | modern | scratch | 9,598,784 | 0.001 | 1.0069 | 0.0007 | 5 |
| `8000/attn` | attn | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 5,462,784 |  |  |  | 3 |
| `8000/attn-routed` | attn | routed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 5,480,004 | 0.001 | 1.1146 | 0.0024 | 5 |
| `8000/both-c1` | both | fixed | 0 | 1 | 0 | 8 | 256 | 8000 | classic | scratch | 994,304 | 0.001 | 1.2054 | 0.0056 | 5 |
| `8000/both-c1-r24` | both | fixed | 0 | 1 | 24 | 8 | 256 | 8000 | classic | scratch | 1,780,736 |  |  |  | 3 |
| `8000/both-c12-l16-modern` | both | fixed | 0 | 12 | 0 | 16 | 256 | 8000 | modern | scratch | 9,602,544 | 0.001 | 1.0214 | 0.0009 | 5 |
| `8000/both-c2` | both | fixed | 0 | 2 | 0 | 8 | 256 | 8000 | classic | scratch | 1,783,040 | 0.001 | 1.1384 | 0.0073 | 5 |
| `8000/both-c6-modern` | both | fixed | 0 | 6 | 0 | 8 | 256 | 8000 | modern | scratch | 4,867,064 |  |  |  | 3 |
| `8000/both-c8` | both | fixed | 0 | 8 | 0 | 8 | 256 | 8000 | classic | scratch | 6,515,456 | 0.001 | 1.0768 | 0.0023 | 3 |
| `8000/both-c9-l12-modern` | both | fixed | 0 | 9 | 0 | 12 | 256 | 8000 | modern | scratch | 7,234,804 |  |  |  | 3 |
| `8000/both-fitted` | both | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | fitted | 3,360,512 |  |  |  | 3 |
| `8000/both-freed` | both | freed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 |  |  |  | 3 |
| `8000/both-frozen-picks` | both | frozen | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 |  |  |  | 3 |
| `8000/both-held` | both | held | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 |  |  |  | 3 |
| `8000/both-kept` | both | kept | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 |  |  |  | 3 |
| `8000/both-l16-modern` | both | fixed | 0 | 4 | 0 | 16 | 256 | 8000 | modern | scratch | 3,294,032 |  |  |  | 3 |
| `8000/both` | both | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,360,512 | 0.001 | 1.1004 | 0.0049 | 5 |
| `8000/both-modern` | both | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | modern | scratch | 3,289,936 |  |  |  | 3 |
| `8000/both-routed-argmax` | both | argmax | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 | 0.001 | 1.1581 | 0.0024 | 5 |
| `8000/both-routed-keys` | both | keys | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,398,016 | 0.001 | 1.1506 | 0.0088 | 5 |
| `8000/both-routed` | both | routed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 | 0.001 | 1.1452 | 0.0042 | 5 |
| `8000/both-stopped-router` | both | stopped | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 3,394,952 |  |  |  | 3 |
| `8000/ff` | ff | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 4,413,184 |  |  |  | 3 |
| `8000/ff-routed` | ff | routed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 4,430,404 | 0.001 | 1.0977 | 0.0048 | 5 |
| `8000/full` | none | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | classic | scratch | 6,515,456 | 0.001 | 1.0767 | 0.0021 | 5 |
| `8000/l16-modern` | none | fixed | 0 | 4 | 0 | 16 | 256 | 8000 | modern | scratch | 12,756,800 |  |  |  | 3 |
| `8000/modern` | none | fixed | 0 | 4 | 0 | 8 | 256 | 8000 | modern | scratch | 6,444,192 |  |  |  | 3 |
| `8000/plain-l1` | none | fixed | 0 | 4 | 0 | 1 | 256 | 8000 | classic | scratch | 987,136 | 0.001 | 1.4265 | 0.0017 | 5 |
| `8000/plain-l2` | none | fixed | 0 | 4 | 0 | 2 | 256 | 8000 | classic | scratch | 1,776,896 | 0.001 | 1.1775 | 0.0025 | 5 |
| `8000/plain-l4` | none | fixed | 0 | 4 | 0 | 4 | 256 | 8000 | classic | scratch | 3,356,416 | 0.001 | 1.1158 | 0.0052 | 5 |
| `8000/plain-l4-modern` | none | fixed | 0 | 4 | 0 | 4 | 256 | 8000 | modern | scratch | 3,287,888 |  |  |  | 3 |
| `8000/plain-l6` | none | fixed | 0 | 4 | 0 | 6 | 256 | 8000 | classic | scratch | 4,935,936 | 0.001 | 1.0952 | 0.0080 | 5 |
| `8000/plain-w128` | none | fixed | 0 | 4 | 0 | 8 | 128 | 8000 | classic | scratch | 1,684,992 | 0.001 | 1.1939 | 0.0067 | 5 |
| `8000/plain-w160` | none | fixed | 0 | 4 | 0 | 8 | 160 | 8000 | classic | scratch | 2,597,696 | 0.001 | 1.1544 | 0.0043 | 5 |
| `8000/plain-w184-modern` | none | fixed | 0 | 4 | 0 | 8 | 184 | 8000 | modern | scratch | 3,360,024 |  |  |  | 3 |
| `8000/plain-w192` | none | fixed | 0 | 4 | 0 | 8 | 192 | 8000 | classic | scratch | 3,707,008 | 0.001 | 1.1177 | 0.0027 | 5 |
| `8000/plain-w224` | none | fixed | 0 | 4 | 0 | 8 | 224 | 8000 | classic | scratch | 5,012,928 | 0.001 | 1.0974 | 0.0056 | 5 |
| `8000/plain-w224-modern` | none | fixed | 0 | 4 | 0 | 8 | 224 | 8000 | modern | scratch | 4,952,368 |  |  |  | 3 |
| `8000/plain-w96` | none | fixed | 0 | 4 | 0 | 8 | 96 | 8000 | classic | scratch | 968,896 | 0.001 | 1.2616 | 0.0040 | 5 |

## The gaps at both budgets

Each plain curve is read at the configuration's stored weights by interpolating mean loss
linearly in the logarithm of stored weights, and the gap is taken to whichever curve is lower
there. Seeds share batches across configurations, so the gap is also computed seed by seed
(the configuration at seed s against that same curve drawn from the plain runs of seed s);
the range of those three is beside each mean. At the long budget seed 0 is also the seed the
learning rates were chosen on, so each seed-0 loss is the lowest of the rates tried; the
column without seed 0 is the gap over the two seeds that took no part in the choice.

| configuration | stored weights | learning rate, 8,000 steps | gap, 8,000 steps | lowest to highest seed | learning rate, 32,000 steps | gap, 32,000 steps | lowest to highest seed | gap without seed 0 | long minus first |
|---|---|---|---|---|---|---|---|---|---|
| ff-routed | 4,430,404 | 0.001 | -0.0032 | -0.0116 to +0.0055 | 0.002 | +0.0046 | +0.0025 to +0.0078 | +0.0029 | +0.0078 |
| attn-routed | 5,480,004 | 0.001 | +0.0263 | +0.0234 to +0.0301 | 0.002 | +0.0207 | +0.0159 to +0.0247 | +0.0203 | -0.0056 |
| both-routed | 3,394,952 | 0.001 | +0.0300 | +0.0202 to +0.0354 | 0.002 | +0.0116 | +0.0107 to +0.0124 | +0.0111 | -0.0185 |
| both-routed-argmax | 3,394,952 | 0.001 | +0.0429 | +0.0389 to +0.0484 | 0.002 | +0.0253 | +0.0225 to +0.0291 | +0.0235 | -0.0176 |
| both-routed-keys | 3,398,016 | 0.001 | +0.0355 | +0.0281 to +0.0492 | 0.002 | +0.0115 | +0.0083 to +0.0154 | +0.0096 | -0.0240 |
| both-c1 | 994,304 | 0.001 | -0.0530 | -0.0550 to -0.0499 | 0.002 | -0.0384 | -0.0397 to -0.0371 | -0.0384 | +0.0146 |
| both-c2 | 1,783,040 | 0.001 | -0.0388 | -0.0433 to -0.0313 | 0.001 | -0.0147 | -0.0232 to -0.0053 | -0.0105 | +0.0240 |
| both | 3,360,512 | 0.001 | -0.0153 | -0.0170 to -0.0136 | 0.002 | -0.0080 | -0.0093 to -0.0067 | -0.0080 | +0.0073 |
| both-c8 | 6,515,456 | 0.001 | +0.0001 | -0.0001 to +0.0004 | 0.002 | +0.0008 | -0.0005 to +0.0025 | -0.0001 | +0.0007 |

Between the two budgets both the learning rate and the number of steps change. The next
table changes the rate alone: the first budget, seed 0 only, with every configuration at 1e-3
and then at the best of the three rates tried for it at that budget (the short sweep below),
both read against the plain curve the first-budget gap above uses. Each loss on the
right-hand side is the lowest of three, and a one-seed gap carries about a seed spread of
noise (0.002 to 0.009 in the per-configuration table); it can show a shift of the size of
the attention-routed and both-routed gaps and not one of the size of the feed-forward routed
gap.

| configuration | plain curve | gap at 0.001 everywhere | best short rate | gap at the best short rates | best minus first |
|---|---|---|---|---|---|
| ff-routed | shallower | -0.0036 | 0.002 | +0.0074 | +0.0110 |
| attn-routed | shallower | +0.0234 | 0.002 | +0.0295 | +0.0061 |
| both-routed | shallower | +0.0345 | 0.002 | +0.0232 | -0.0114 |
| both-routed-argmax | shallower | +0.0484 | 0.002 | +0.0384 | -0.0101 |
| both-routed-keys | shallower | +0.0492 | 0.002 | +0.0277 | -0.0215 |
| both-c1 | narrower | -0.0499 | 0.002 | -0.0479 | +0.0020 |
| both-c2 | shallower | -0.0433 | 0.002 | -0.0460 | -0.0027 |
| both | shallower | -0.0136 | 0.002 | -0.0180 | -0.0044 |

The plain curves the gaps are read against, at both budgets:

| configuration | stored weights | loss, 8,000 steps at 0.001 | seed sd | chosen learning rate | loss, 32,000 steps | seed sd | long minus first |
|---|---|---|---|---|---|---|---|
| plain-w96 | 968,896 | 1.2616 | 0.0040 | 0.002 | 1.1599 | 0.0010 | -0.1017 |
| plain-w128 | 1,684,992 | 1.1939 | 0.0067 | 0.004 | 1.0779 | 0.0060 | -0.1160 |
| plain-w160 | 2,597,696 | 1.1544 | 0.0043 | 0.004 | 1.0413 | 0.0017 | -0.1130 |
| plain-w192 | 3,707,008 | 1.1177 | 0.0027 | 0.002 | 1.0138 | 0.0013 | -0.1039 |
| plain-w224 | 5,012,928 | 1.0974 | 0.0056 | 0.002 | 0.9980 | 0.0038 | -0.0994 |
| plain-l1 | 987,136 | 1.4265 | 0.0017 | 0.002 | 1.3775 | 0.0013 | -0.0490 |
| plain-l2 | 1,776,896 | 1.1775 | 0.0025 | 0.002 | 1.1184 | 0.0004 | -0.0591 |
| plain-l4 | 3,356,416 | 1.1158 | 0.0052 | 0.002 | 1.0320 | 0.0013 | -0.0838 |
| plain-l6 | 4,935,936 | 1.0952 | 0.0080 | 0.002 | 1.0019 | 0.0022 | -0.0933 |
| full | 6,515,456 | 1.0767 | 0.0021 | 0.002 | 0.9833 | 0.0012 | -0.0933 |

### Long budget, both plain curves

| configuration | learning rate | stored weights | mean loss | seed sd | narrower plain at equal stored weights | minus narrower | shallower plain at equal stored weights | minus shallower | minus the better plain |
|---|---|---|---|---|---|---|---|---|---|
| ff-routed | 0.002 | 4,430,404 | 1.0090 | 0.0014 | 1.0045 | +0.0046 | 1.0103 | -0.0013 | +0.0046 |
| attn-routed | 0.002 | 5,480,004 | 1.0137 | 0.0032 | 0.9930 | +0.0207 | 0.9949 | +0.0188 | +0.0207 |
| both-routed | 0.002 | 3,394,952 | 1.0322 | 0.0013 | 1.0206 | +0.0116 | 1.0311 | +0.0011 | +0.0116 |
| both-routed-argmax | 0.002 | 3,394,952 | 1.0459 | 0.0021 | 1.0206 | +0.0253 | 1.0311 | +0.0148 | +0.0253 |
| both-routed-keys | 0.002 | 3,398,016 | 1.0321 | 0.0022 | 1.0205 | +0.0115 | 1.0310 | +0.0010 | +0.0115 |
| both-c1 | 0.002 | 994,304 | 1.1177 | 0.0008 | 1.1560 | -0.0384 | 1.3743 | -0.2567 | -0.0384 |
| both-c2 | 0.001 | 1,783,040 | 1.0583 | 0.0039 | 1.0731 | -0.0147 | 1.1179 | -0.0595 | -0.0147 |
| both | 0.002 | 3,360,512 | 1.0134 | 0.0012 | 1.0214 | -0.0080 | 1.0319 | -0.0185 | -0.0080 |
| both-c8 | 0.002 | 6,515,456 | 0.9841 | 0.0008 | 0.9833 | +0.0008 | 0.9833 | +0.0008 | +0.0008 |

### First budget, both plain curves

| configuration | learning rate | stored weights | mean loss | seed sd | narrower plain at equal stored weights | minus narrower | shallower plain at equal stored weights | minus shallower | minus the better plain |
|---|---|---|---|---|---|---|---|---|---|
| ff-routed | 0.001 | 4,430,404 | 1.0977 | 0.0047 | 1.1057 | -0.0080 | 1.1010 | -0.0032 | -0.0032 |
| attn-routed | 0.001 | 5,480,004 | 1.1146 | 0.0024 | 1.0903 | +0.0242 | 1.0882 | +0.0263 | +0.0263 |
| both-routed | 0.001 | 3,394,952 | 1.1452 | 0.0041 | 1.1268 | +0.0184 | 1.1152 | +0.0300 | +0.0300 |
| both-routed-argmax | 0.001 | 3,394,952 | 1.1581 | 0.0024 | 1.1268 | +0.0313 | 1.1152 | +0.0429 | +0.0429 |
| both-routed-keys | 0.001 | 3,398,016 | 1.1506 | 0.0088 | 1.1267 | +0.0239 | 1.1151 | +0.0355 | +0.0355 |
| both-c1 | 0.001 | 994,304 | 1.2054 | 0.0056 | 1.2584 | -0.0530 | 1.4235 | -0.2181 | -0.0530 |
| both-c2 | 0.001 | 1,783,040 | 1.1384 | 0.0073 | 1.1887 | -0.0503 | 1.1771 | -0.0388 | -0.0388 |
| both | 0.001 | 3,360,512 | 1.1004 | 0.0049 | 1.1278 | -0.0274 | 1.1157 | -0.0153 | -0.0153 |
| both-c8 | 0.001 | 6,515,456 | 1.0768 | 0.0023 | 1.0767 | +0.0001 | 1.0767 | +0.0001 | +0.0001 |

`both-routed` and `plain-l4` are an equal-storage pair that needs no interpolation: the same 4
feed-forward and 4 attention chunks, applied 8 times with routing or 4 times without. The
routed model adds 38,536 weights (two routers and four more modules' layer norms).

## Choosing the learning rate

The rate is chosen in two stages, each one seed (seed 0), and the choice is made at the
budget it is used at. The warm-up (200 steps) and the cosine decay to a tenth of the peak are
the same at every rate and budget.

Short sweep: 8,000 steps at peak rates 5e-4, 1e-3 and 2e-3. The 1e-3 run is the first
experiment's seed-0 run. Lowest loss in bold; the last column is how far the next-best rate
is behind it.

| configuration | 0.0005 | 0.001 | 0.002 | lowest | lead over the next |
|---|---|---|---|---|---|
| full | 1.1072 | 1.0784 | **1.0538** | 0.002 | 0.0246 |
| plain-w96 | 1.3421 | 1.2638 | **1.2306** | 0.002 | 0.0332 |
| plain-w128 | 1.2433 | 1.1949 | **1.1674** | 0.002 | 0.0274 |
| plain-w160 | 1.1878 | 1.1503 | **1.1185** | 0.002 | 0.0318 |
| plain-w192 | 1.1527 | 1.1194 | **1.0837** | 0.002 | 0.0357 |
| plain-w224 | 1.1208 | 1.0915 | **1.0648** | 0.002 | 0.0267 |
| plain-l1 | 1.4541 | 1.4254 | **1.4204** | 0.002 | 0.0050 |
| plain-l2 | 1.2171 | 1.1750 | **1.1659** | 0.002 | 0.0091 |
| plain-l4 | 1.1657 | 1.1113 | **1.0984** | 0.002 | 0.0129 |
| plain-l6 | 1.1317 | 1.1021 | **1.0743** | 0.002 | 0.0278 |
| ff-routed | 1.1460 | 1.1011 | **1.0884** | 0.002 | 0.0126 |
| attn-routed | 1.1429 | 1.1166 | **1.0961** | 0.002 | 0.0205 |
| both-routed | 1.1906 | 1.1455 | **1.1208** | 0.002 | 0.0247 |
| both-routed-argmax | 1.2087 | 1.1594 | **1.1360** | 0.002 | 0.0234 |
| both-routed-keys | 1.1991 | 1.1602 | **1.1253** | 0.002 | 0.0349 |
| both-c1 | 1.2404 | 1.2107 | **1.1797** | 0.002 | 0.0310 |
| both-c2 | 1.1882 | 1.1313 | **1.1195** | 0.002 | 0.0118 |
| both | 1.1466 | 1.0976 | **1.0802** | 0.002 | 0.0174 |

Every configuration's best short rate is 2e-3, the highest of the three, by 0.005 to 0.036
over 1e-3: a short budget rewards a high rate. A rate chosen here would therefore say more
about the budget than about the configuration, which is why the short sweep only names where
the long sweep starts, and why the first experiment's single rate of 1e-3 was low for every
configuration at once.

Long sweep: 32,000 steps at the best short rate and the better of its neighbours in the
short sweep. The rate with the lowest long loss is the configuration's rate, and its run is
the configuration's seed-0 long run; seeds 1 and 2 are then trained at that rate. A winner on
the edge of the rates tried gets the next rate a factor of two beyond it added, and the rule
is applied again, in two cases: when the winner is not the best short rate (the long budget
moved the optimum, so that side is followed until a tried rate lies beyond the winner), and
when it leads the next-best rate by more than 0.005. A run whose logged training loss stops being
finite is recorded with an infinite loss and loses.

| configuration | 0.0005 | 0.001 | 0.002 | 0.004 | 0.008 | lowest | lead over the next |
|---|---|---|---|---|---|---|---|
| full |  | 1.0003 | **0.9819** | 0.9840 |  | 0.002 | 0.0021 |
| plain-w96 |  | 1.1649 | **1.1602** |  |  | 0.002 | 0.0047 |
| plain-w128 |  | 1.1100 | 1.1017 | **1.0838** | 1.0862 | 0.004 | 0.0024 |
| plain-w160 |  | 1.0679 | 1.0484 | **1.0399** | 1.0499 | 0.004 | 0.0085 |
| plain-w192 |  | 1.0406 | **1.0125** | 1.0145 |  | 0.002 | 0.0020 |
| plain-w224 |  | 1.0124 | **0.9946** | 0.9991 |  | 0.002 | 0.0046 |
| plain-l1 |  | 1.3788 | **1.3764** |  |  | 0.002 | 0.0024 |
| plain-l2 |  | 1.1195 | **1.1182** |  |  | 0.002 | 0.0013 |
| plain-l4 |  | 1.0388 | **1.0317** | 1.0372 |  | 0.002 | 0.0055 |
| plain-l6 |  | 1.0215 | **1.0043** | 1.0072 |  | 0.002 | 0.0029 |
| ff-routed |  | 1.0123 | **1.0098** |  |  | 0.002 | 0.0025 |
| attn-routed |  | 1.0163 | **1.0117** |  |  | 0.002 | 0.0046 |
| both-routed |  | 1.0394 | **1.0316** | 1.0366 |  | 0.002 | 0.0049 |
| both-routed-argmax |  | 1.0593 | **1.0483** | 1.2190 |  | 0.002 | 0.0110 |
| both-routed-keys |  | 1.0477 | **1.0346** | 1.0362 |  | 0.002 | 0.0016 |
| both-c1 |  | 1.1267 | **1.1184** | 1.1207 |  | 0.002 | 0.0023 |
| both-c2 | 1.0752 | **1.0548** | 1.0553 |  |  | 0.001 | 0.0004 |
| both |  | 1.0167 | **1.0122** |  |  | 0.002 | 0.0045 |

`both-c8`, the full control computed through the bank code, trains at the full control's rate.
Drawn, ends and movable maps use the mod map's rate.
At the first budget such a cell runs its three seeds at 1e-3 like any other.

Limits of this choice: it is made on one seed, so where two rates differ by less than the
seed spread the pick between them is arbitrary; and a winner that is the best short rate
and leads by 0.005 or less has no rate tried beyond it, so a rate beyond it could be better
by a similar amount. The feed-forward routed gap is of that size at both budgets.

## What was cut

- The long sweep starts from two rates per configuration and adds more only under the rule
  above. Six configurations ended with two long rates; a third for each would have added
  about three hours of the GPU.
- The two other routers were run for the model with both banks routed only. Feed-forward-only
  and attention-only versions of them would be four more configurations, about 21 hours of
  the GPU, and the both-routed pair already answers what they were added to ask.
- No configuration was trained under another optimizer: a check under Muon would need its own
  rate sweeps and long runs and was left out.
- The validation split that scores every cell also chooses each cell's learning rate. The
  last 5 MB of enwik8 choose nothing, and a run trained since that score was added also
  records its loss there (the held-out column of the table of every run). Earlier runs
  kept no weights and have no such score. Every comparison and every hypothesis status is
  computed from validation loss; the held-out score is a check beside it.

## Setup

- Data: enwik8, the first 100 MB of an English Wikipedia dump (text under CC BY-SA 3.0 and
  GFDL). Bytes are the tokens (vocabulary 256). The first 90 MB train, the next 5 MB validate and the last 5 MB are held out;
  validation loss is over all 19,531 non-overlapping 256-byte windows of that split.
- Model: pre-norm decoder-only transformer, 8 modules, width 256, 4 heads, context 256,
  learned positions. A module is one layer: an attention step and a feed-forward step.
- Budget: 8,000 steps of 64 windows in the first experiment and 32,000 in the second, AdamW
  (peak rate 1e-3 in the first experiment and the chosen rate in the second, 200 warm-up
  steps, cosine decay to a tenth of the peak over the run, weight decay 0.1 on matrices and
  embeddings), mixed precision (float16 autocast), gradient clipping at 1. Seeds 0, 1, 2 set
  both the initial weights and the batches.
- Bank: 4 chunks of each routed kind for 8 modules. A feed-forward chunk is both linear maps
  of a feed-forward step; an attention chunk is the query/key/value map and the output map.
- Router: one per routed kind, shared by all modules, 64 units wide. It scores the chunks from
  the token's normalised hidden state plus a learned vector for the asking module:
  `score(tanh(data(x) + asker[module]))`, where `score` is a linear map to one score per
  chunk.
- Key-per-chunk router (`both-routed-keys`): each chunk has a learned key of 64 numbers; the
  score of a chunk is the dot product of its key with a query, `query(x + asker[module])`, a
  linear map of the token's normalised hidden state plus the asking module's vector. It
  differs from the router above in having no nonlinearity and no per-chunk bias and in adding
  the module's vector before the linear map. Keys start at the scale of the other router's
  scoring weights, so both start equally close to indifferent. The pick is trained the same
  way.
- Noise-free router (`both-routed-argmax`): the router above, but training takes the
  highest-scoring chunk with no Gumbel noise; the gradient still flows through the softmax.
- Fixed map (`both-c1`, `both-c2`, `both`, `both-c8`): no
  router; module i always computes with chunk i mod N, for N = 1, 2, 4, 8 chunks of each kind.
  Every module keeps its own layer norms, as in every other configuration. The equal-storage
  plain partner of N chunks is the plain model of N modules (`plain-l1`, `plain-l2`,
  `plain-l4`, `full`); the fixed map stores (8 - N) x 1,024 more weights than its partner,
  the layer norms of the extra modules.
- Training the hard pick: straight-through Gumbel-softmax at temperature 1. The forward pass
  always computes with exactly one chunk per token per module, sampled with Gumbel noise, and
  the gradient flows through the softmax. This was chosen over a soft mixture annealed to a
  hard one because the network trained is the network evaluated from the first step: no
  schedule, and no gap between soft training and hard inference to close. Validation takes the
  highest-scoring chunk without noise.
- Attention with per-token picks: mixed keys. A token computes its query, key, value and
  output projection under its own chunk; a query reads keys and values that other tokens wrote
  under theirs. Inference with one key/value cache runs exactly this way, and training runs
  the same computation. Recomputing keys under the querying token's chunk would need one
  cache per chunk, spending the memory the bank saves.
- Private weights: each module keeps its own two layer norms (1,024 weights per module). No
  other per-module add-on. Stored weights count every parameter: bank chunks, routers and
  their module vectors, layer norms, embeddings and the output head.
- Hardware: one RTX 2080, 8 GB, shared with other work, so the times of these two
  experiments are indicative: their runs recorded wall time, and one slowed or paused by
  other work on the GPU counts that time. Runs
  were trained one at a time. During
  training a routed step computes every chunk for every token (the straight-through gradient
  needs them), which is why routed runs take longer; a hard pick needs only the picked chunk
  at inference, which this code does not exploit. `both-c8` and `both` pay a
  bookkeeping cost per chunk that `full` does not, so their times are not comparable to it.

## Sanity check: N = M, every module forced to its own chunk

`both-c8` runs the routed code path with a bank of 8 chunks of each kind and no router:
module i always computes with chunk i. It starts from the same initial weights and sees the
same batches as `full` at the same seed, so the comparison is paired by seed. First budget:

| configuration | stored weights | seed 0 | seed 1 | seed 2 | mean | seed sd |
|---|---|---|---|---|---|---|
| full | 6,515,456 | 1.0784 | 1.0744 | 1.0772 | 1.0767 | 0.0021 |
| both-c8 | 6,515,456 | 1.0788 | 1.0743 | 1.0773 | 1.0768 | 0.0023 |
| both-c8 minus full |  | +0.0004 | -0.0001 | +0.0000 | +0.0001 |  |

Long budget, both at the full control's rate:

| configuration | stored weights | seed 0 | seed 1 | seed 2 | mean | seed sd |
|---|---|---|---|---|---|---|
| full | 6,515,456 | 0.9819 | 0.9843 | 0.9837 | 0.9833 | 0.0012 |
| both-c8 | 6,515,456 | 0.9845 | 0.9847 | 0.9832 | 0.9841 | 0.0008 |
| both-c8 minus full |  | +0.0025 | +0.0004 | -0.0005 | +0.0008 |  |

At the first budget the per-seed differences (+0.0004, -0.0001, +0.0000) are a fifth or less
of the full control's seed sd (0.0021). At the long budget they are +0.0025, +0.0004 and
-0.0005, mean +0.0008, against a seed sd of 0.0012: the two start from the same weights and
compute the same function in a different order of operations, and over 32,000 steps of
half-precision arithmetic their trajectories drift apart by about as much as two seeds do.
The routed code path with N = M reproduces the full control at both budgets.

## Why did the fixed map beat the learned router?

In the first experiment `both`, the same two banks with module i fixed to chunk
i mod 4, beat `both-routed` by 0.045. Two things separate them besides the choice itself: the
routed model trains under sampling noise (every pick is drawn with Gumbel noise), and its
router has one particular form. `both-routed-argmax` removes the noise and
`both-routed-keys` changes the form. All four store the same banks; at the same seed they
see the same batches. Long budget, each at its chosen rate:

| configuration | learning rate | stored weights | seed 0 | seed 1 | seed 2 | mean | seed sd | minus both | lowest to highest seed |
|---|---|---|---|---|---|---|---|---|---|
| both | 0.002 | 3,360,512 | 1.0122 | 1.0136 | 1.0145 | 1.0134 | 0.0012 |  |  |
| both-routed | 0.002 | 3,394,952 | 1.0316 | 1.0336 | 1.0312 | 1.0322 | 0.0013 | +0.0187 | +0.0167 to +0.0200 |
| both-routed-argmax | 0.002 | 3,394,952 | 1.0483 | 1.0446 | 1.0449 | 1.0459 | 0.0021 | +0.0325 | +0.0304 to +0.0361 |
| both-routed-keys | 0.002 | 3,398,016 | 1.0346 | 1.0304 | 1.0312 | 1.0321 | 0.0022 | +0.0186 | +0.0167 to +0.0225 |

First budget, every one at 1e-3:

| configuration | learning rate | stored weights | seed 0 | seed 1 | seed 2 | mean | seed sd | minus both | lowest to highest seed |
|---|---|---|---|---|---|---|---|---|---|
| both | 0.001 | 3,360,512 | 1.0976 | 1.0975 | 1.1061 | 1.1004 | 0.0049 |  |  |
| both-routed | 0.001 | 3,394,952 | 1.1455 | 1.1492 | 1.1409 | 1.1452 | 0.0041 | +0.0448 | +0.0348 to +0.0516 |
| both-routed-argmax | 0.001 | 3,394,952 | 1.1594 | 1.1553 | 1.1596 | 1.1581 | 0.0024 | +0.0577 | +0.0535 to +0.0618 |
| both-routed-keys | 0.001 | 3,398,016 | 1.1602 | 1.1429 | 1.1488 | 1.1506 | 0.0088 | +0.0502 | +0.0427 to +0.0625 |

Neither the sampling noise nor the router's form explains it. Removing the noise made the
model worse at both budgets: `both-routed-argmax` is 0.014 above `both-routed` at the long
budget (1.0459 against 1.0322, every seed) and 0.013 above it at the first, and its router
ends far less decided (it gives its pick a probability of 0.51 to 0.56, where the two sampled
both-routed models give 0.85 to 0.96), so the noise was helping the router commit and not costing loss.
Changing the form changed nothing: `both-routed-keys` ends at 1.0321, within 0.0001 of
`both-routed`, and at the first budget it is 0.005 above it, inside its own seed sd of 0.009.
All three routed models stay 0.019 to 0.033 above the fixed map at the long budget (0.045 to
0.058 at the first). What separates the routed models from the fixed map is therefore
something these two arms leave in place: every module choosing among all four chunks token by
token, trained through a hard pick. The longer budget and tuned rates closed three fifths of
the distance (0.045 to 0.019) without either change to the router.

### Freezing the picks

Round 9 of the loop tested one explanation of the distance: that routers lock in early
picks which make a poor map. `both-frozen-picks` trains as `both-routed` for a quarter of
the run, then fixes every module to the chunk its router picked most often on training text
and trains on with no router. It reaches 1.0683, against 1.0134 for the mod map over the
same banks and 1.0321 for the model that keeps picking per token: 0.055 above the mod map,
at every seed (0.047 to 0.063), and 0.036 above the routed model. The hypothesis
`picking-lock-in` is supported by its rule, which asks only that the frozen model lose to
the mod map.

The run files show what the frozen maps are. Numbering chunks as stored, the three seeds
froze the feed-forward bank to 3 2 1 1 2 2 2 2, 1 3 0 0 0 0 0 0 and 3 2 0 0 0 0 0 0, and
the attention bank to 3 1 1 3 3 3 3 1, 1 1 2 1 1 1 2 2 and 0 0 0 0 2 2 0 2. Every one
leaves chunks unused, attention two of its four and feed-forward one, and puts four to six
modules in a row on one feed-forward chunk. The frozen model still stores all four chunks
of each kind, 3,394,952 weights, and ends above the mod map with two chunks, which stores
1,783,040 and reaches 1.0583. The logged validation loss rises from 1.20 to 1.32 across
the freeze and ends 0.03 to 0.04 above the routed model's.

What this does and does not say. The map a router's common picks make after a quarter of
training is a poor one to commit to. It does not show that the routed model loses because
it is locked into that map: the routed model beats its frozen counterpart by 0.036, and in
five of the six banks the routed runs' most common picks at the end of training are not
the map frozen at the quarter point. Nor does it separate the layout from the switch: no
model was trained from the start on one of these collapsed maps, so some of the 0.055 may
be the cost of changing the model a quarter of the way in.

### Stopping the router, and what the three picking hypotheses show together

Round 10 trained `both-stopped-router`: routed as before, but after a quarter of training
the routers' weights are held still while every module goes on picking per token. It
reaches 1.0336, against 1.0321 for the model whose router learns throughout: 0.0015 above
it on average (0.0004, 0.0030 and 0.0011 at the three seeds), inside the stopped model's
seed standard deviation of 0.0026. That finishes the comparisons of all three hypotheses:

- `picking-lock-in`, supported by its rule: picks frozen to one chunk per module lose to the
  mod map, by 0.055.
- `picking-chase`, open: its comparison is finished and does not separate the two. With the
  router held still for the last three quarters of training the model ends a little higher
  at every seed, by less than its own seed spread. If the per-token pick lost because the router and the chunks kept
  chasing each other, stopping the router should have helped; the numbers lean against that
  explanation without refuting it by the rule.
- `picking-worse-function`, refuted: it claimed that under a router that no longer moves,
  one chunk per module (the frozen picks) beats mixing chunks token by token (the stopped
  router). The frozen model is worse at every seed, by 0.027 to 0.040. Under the routers
  these models learn, picking per token is the better use of them, not the worse.

In plain words. The per-token pick ends 0.019 above the mod map. What the router learns
after the first quarter of training makes no measurable difference to that: a router
stopped there ends within 0.002 of one that keeps learning, while the chunks go on
training under it. The distance is not sampling noise or the router's form either (the two
other routers above). The frozen picks show one more thing, and suggest a reading of it.
What they show: each module's most common pick falls on two or three of the four chunks,
with long runs of modules on one chunk, where the mod map spreads the modules evenly, and
a model committed to those picks ends 0.055 above the mod map, while the routed model, by
going on picking per token, ends 0.036 below the frozen one. No chunk goes unused in the
routed model: pooled over modules its feed-forward picks are close to even, and its
attention picks are not (one chunk gets under a tenth of them and another nearly half; the
usage tables under "How much picks vary by input"). The reading this suggests, and no run
tests: the routers arrive at a poor assignment of modules to chunks, and the per-token pick
pays for it. What stays open is whether the 0.019 is the price of that assignment or of
mixing chunks token by token as such. None of the runs above has a per-token pick laid
over a good assignment. The next section builds two.

### A pick laid over the mod map: freed, held and kept

Three pick values put a per-token pick over the assignment known to be good, the mod map.

`freed` starts as the mod map. For the first quarter of training every module computes
through its mod-map chunk and the routers are idle, so the chunks specialise under the map.
From then on the routers pick per token, and the score of the module's mod-map chunk
carries a bonus that starts at 6 and falls in a straight line to nothing by half of
training. At that bonus an untrained router leaves the map on 0.7% of sampled picks,
so the handover does not jolt the model; the second half of training has no bonus, and the
model evaluated is the router alone. The quarter is the point the frozen and stopped
diagnostics above use.

`held` is a per-token pick from the first step with a constant bonus of 2 on the score of
the module's mod-map chunk, kept at evaluation. An untrained router then puts 71% of a
module's picks on its mod-map chunk. The bonus is a standing lean, not a lock: a trained
router can outvote it token by token, and could learn to cancel it for a module outright,
so the table below is what says whether the assignment stayed the mod map's.

`kept` holds the assignment by force, with no handover. It is a per-token pick from the
first step whose bonus toward the module's mod-map chunk is set by a rule: it starts at
nothing and after every training step moves by 0.1 times how far the share of the
module's tokens whose top-scoring chunk is its mod-map chunk fell short of 60%
(up) or was over it (down), never below nothing. The rule watches the top-scoring chunk,
the pick evaluation uses, and not the sampled one. A module whose router votes for the map
anyway ends with no bonus; one whose router votes away is pushed back toward 60%
of its top picks on the map, the rule's target, and no further. The bonus each module ends with is used
at evaluation and is the last column of the table. What it leaves open: a `kept` model
that beats the free pick would show that some concentrated assignment helps, and no run
here separates the mod map's from another.

All three store what `both-routed` stores (the banks and the routers, 1.0% above the mod
map; `kept` also one bonus per module per bank) and choose their learning rate by the same
protocol. How far the picks sit from the mod map
at the end of training, on validation text, is in the table below. A model whose picks
never leave the map is the mod map and shows nothing about picking. The free per-token pick
is listed for scale only: nothing ties its routers' numbering of the chunks to the mod
map's, so three quarters of its picks fall off the map by chance.

| configuration | bank | seed | share of picks off the mod map | the same, per module | modules whose most common pick is the mod map's | share of all picks, per chunk | kept bonus at the end, per module |
|---|---|---|---|---|---|---|---|
| both-routed | feed-forward | 0 | 0.78 | 1.00 0.71 0.64 0.90 0.78 0.75 0.60 0.86 | 2 of 8 | 0.21 0.23 0.34 0.22 |  |
| both-routed | attention | 0 | 0.75 | 1.00 0.54 0.85 0.58 0.92 0.67 0.85 0.60 | 2 of 8 | 0.08 0.47 0.12 0.34 |  |
| both-routed | feed-forward | 1 | 0.81 | 1.00 0.97 0.83 0.72 0.64 0.83 0.75 0.73 | 1 of 8 | 0.31 0.25 0.17 0.26 |  |
| both-routed | attention | 1 | 0.81 | 1.00 0.92 0.71 0.93 0.82 0.71 0.68 0.72 | 1 of 8 | 0.15 0.40 0.32 0.12 |  |
| both-routed | feed-forward | 2 | 0.81 | 1.00 0.90 0.74 0.84 0.58 0.81 0.75 0.86 | 1 of 8 | 0.37 0.15 0.25 0.24 |  |
| both-routed | attention | 2 | 0.69 | 0.16 0.98 0.47 0.94 0.64 0.80 0.71 0.77 | 3 of 8 | 0.46 0.14 0.31 0.09 |  |
| both-freed | feed-forward | 0 | 0.00 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 | 8 of 8 | 0.25 0.25 0.25 0.25 |  |
| both-freed | attention | 0 | 0.29 | 0.00 1.00 0.41 0.17 0.00 0.00 0.45 0.30 | 7 of 8 | 0.43 0.24 0.14 0.19 |  |
| both-freed | feed-forward | 1 | 0.00 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 | 8 of 8 | 0.25 0.25 0.25 0.25 |  |
| both-freed | attention | 1 | 0.22 | 0.00 0.00 1.00 0.09 0.01 0.04 0.34 0.26 | 7 of 8 | 0.44 0.27 0.08 0.21 |  |
| both-freed | feed-forward | 2 | 0.00 | 0.00 0.00 0.00 0.00 0.00 0.00 0.00 0.00 | 8 of 8 | 0.25 0.25 0.25 0.25 |  |
| both-freed | attention | 2 | 0.43 | 0.00 0.00 0.97 0.66 0.00 0.47 0.32 1.00 | 5 of 8 | 0.33 0.44 0.19 0.04 |  |
| both-held | feed-forward | 0 | 0.62 | 0.00 0.69 0.58 0.69 0.98 0.74 0.66 0.61 | 3 of 8 | 0.14 0.24 0.33 0.29 |  |
| both-held | attention | 0 | 0.57 | 0.00 0.34 0.66 0.44 0.80 0.87 0.72 0.69 | 3 of 8 | 0.28 0.17 0.23 0.33 |  |
| both-held | feed-forward | 1 | 0.59 | 0.00 0.34 0.75 0.65 0.84 0.81 0.75 0.55 | 4 of 8 | 0.24 0.24 0.21 0.31 |  |
| both-held | attention | 1 | 0.74 | 0.99 0.98 0.21 0.59 0.85 0.82 0.68 0.80 | 3 of 8 | 0.13 0.27 0.42 0.18 |  |
| both-held | feed-forward | 2 | 0.59 | 0.00 0.44 0.53 0.72 0.80 0.84 0.74 0.64 | 4 of 8 | 0.25 0.20 0.30 0.25 |  |
| both-held | attention | 2 | 0.61 | 1.00 0.00 0.32 0.37 0.86 0.78 0.80 0.73 | 3 of 8 | 0.15 0.42 0.18 0.25 |  |
| both-kept | feed-forward | 0 | 0.44 | 0.21 0.35 0.50 0.56 0.38 0.60 0.36 0.57 | 8 of 8 | 0.24 0.27 0.32 0.18 | 0.0 438.3 319.0 811.0 589.5 438.6 415.7 811.0 |
| both-kept | attention | 0 | 0.24 | 0.30 0.40 0.18 0.22 0.38 0.22 0.00 0.20 | 8 of 8 | 0.17 0.18 0.29 0.36 | 254.7 353.9 726.0 0.0 248.4 0.0 726.3 0.0 |
| both-kept | feed-forward | 1 | 0.39 | 0.01 0.36 0.54 0.54 0.43 0.37 0.46 0.40 | 8 of 8 | 0.29 0.21 0.18 0.32 | 0.0 684.0 591.6 563.1 574.3 684.0 591.5 563.1 |
| both-kept | attention | 1 | 0.41 | 0.38 0.59 0.14 0.35 0.56 0.43 0.48 0.38 | 6 of 8 | 0.19 0.21 0.43 0.17 | 545.9 323.7 0.0 429.5 548.2 117.8 320.3 405.1 |
| both-kept | feed-forward | 2 | 0.42 | 0.00 0.47 0.56 0.51 0.33 0.47 0.38 0.62 | 7 of 8 | 0.31 0.17 0.33 0.20 | 0.0 592.2 443.0 701.1 552.0 583.9 526.9 701.1 |
| both-kept | attention | 2 | 0.39 | 0.00 0.44 0.45 0.45 0.46 0.54 0.37 0.43 | 7 of 8 | 0.53 0.15 0.18 0.14 | 0.0 477.4 495.1 514.5 487.4 514.2 406.2 483.7 |

Round 12 trained `both-freed`. It ends at 1.0320, against 1.0134 for the mod map: above it
at every seed, by 0.0189, 0.0143 and 0.0226. It ends level with the pick learned from the
first step (1.0321): freed minus learned is -0.0005, -0.0057 and +0.0059 at the three
seeds.

The freed picks did leave the map, in one bank. The feed-forward routers reproduce the mod
map: no validation pick is off it at two seeds, and 108 of 40 million at the third. The
attention routers put 29%, 22% and 43% of picks off the map, while 7, 7 and 5 of the 8
modules still pick their mod-map chunk most often. So the freed model's feed-forward
picks are the mod map's, and its attention picks are a per-token pick over the mod map. The
logged validation loss shows when the distance opens: up to the handover the freed model
tracks the mod map (within 0.005 at step 8,000), a thousand steps into the handover it is
0.03 to 0.06 above it, and it ends 0.014 to 0.022 above it; after step 9,000 the distance
is never under 0.011 at any seed. These runs do not say why the handover costs that: the
attention picks leaving the map and the decaying bonus arrive together.

Round 13 trained `both-held`. It ends at 1.0346 at rate 0.001, against 1.0321 for the free
per-token pick (above it by 0.0008, 0.0036 and 0.0030) and 1.0134 for the mod map (above it
by 0.0202, 0.0236 and 0.0197). The bonus did not hold the assignment. The routers outvoted
it on 59% to 62% of feed-forward picks and 57% to 74% of attention picks, and the mod-map
chunk is the most common pick of 3, 4 and 4 of the 8 feed-forward modules and of 3 of the 8
attention modules at every seed. It did move the picks: beside the free per-token pick's
78% to 81% and 69% to 81% off the map, that is about 20 points nearer the map in the
feed-forward bank and about 11 in the attention bank (18, 7 and 8 by seed). The two hypotheses about the held
pick are refuted by their rule, for a standing bonus of 2: against the mod map by a wide
margin, and against the free pick narrowly (the mean difference of 0.0025 clears the larger
seed spread by 0.00004 on the ledger's four-decimal losses, and would not on unrounded
ones). The round is not a test of a per-token pick over an assignment kept even, because
none was kept.

Round 14 trained `both-kept`. It ends at 1.0618 at rate 0.002 (1.0547, 1.0720, 1.0586),
above the mod map by 0.0425, 0.0584 and 0.0441 and above the free per-token pick by
0.0231, 0.0384 and 0.0274: the worst of the three, and both its hypotheses are refuted by
their rule. The rule held most of the assignment and not its target: 39% to 44% of
feed-forward picks and 24% to 41% of attention picks are off the map, and the mod-map
chunk is the most common pick of 8, 8 and 7 of the 8 feed-forward modules and of 8, 6 and 7
of the 8 attention modules. The bonuses are in the last column of the table. Eight of the
48 modules (two banks, three seeds) ended with no bonus, each with at least 78% of its
picks on the map. The other 40 ended with a bonus between 118 and 811, 60 to 400 times the
held pick's 2, and 24 of those 40 still ended under 60% on the map on
validation text, as low as 38%. A bonus grows only while its module is short of the share,
so bonuses that size mean the rule lagged its routers for most of training. This run is a
rule and its routers pulling against each other; it does not show what a router that
settled on the mod map of its own accord would reach. None of the three picks produced
that router.

What the three show together. A pick laid over the mod map did not beat the mod map in any
of the three forms, and did not beat the free pick either. Nearest the map first, by the
share of picks off it: freed 1.0320, kept 1.0618, held 1.0346, and the free pick 1.0321.
In these three rounds the loss did not fall as the picks sat nearer the mod map. Each of
the three also differs from the free pick in something besides its assignment: the freed
pick has a handover, the held pick trained at another rate, the kept pick has its rule.
What these rounds do not show: which bank the cost sits in (only the freed runs speak to
it, with their handover in the way), a pick freed in one bank only, or any of these at
more steps.

## Reuse without a router, by number of chunks

The fixed map at 4 chunks is cycle sharing in the sense of Takase and Kiyono (2021, "Lessons
on Parameter Sharing across Layers in Transformers", arXiv:2104.06022): a stack of N layers
applied repeatedly. At 1 chunk it is ALBERT-style sharing (Lan et al., 2020, "ALBERT: A Lite
BERT for Self-supervised Learning of Language Representations"): one layer applied 8 times.
At 8 chunks it is the full control. Unlike both, every module here keeps its own layer norms.
Each is set beside the plain model of as many modules as
it has chunks, which stores the same chunks and applies each once, and beside the plain
curve at its stored weights.

| chunks | configuration | stored weights | plain partner | loss, 8,000 steps | partner's loss | minus partner | lowest to highest seed | gap to the plain curve | curve | loss, 32,000 steps | partner's loss | minus partner | lowest to highest seed | gap to the plain curve | curve |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | both-c1 | 994,304 | plain-l1 | 1.2054 | 1.4265 | -0.2211 | -0.2289 to -0.2147 | -0.0530 | narrower | 1.1177 | 1.3775 | -0.2599 | -0.2623 to -0.2580 | -0.0384 | narrower |
| 2 | both-c2 | 1,783,040 | plain-l2 | 1.1384 | 1.1775 | -0.0391 | -0.0437 to -0.0316 | -0.0388 | shallower | 1.0583 | 1.1184 | -0.0600 | -0.0634 to -0.0555 | -0.0147 | narrower |
| 4 | both | 3,360,512 | plain-l4 | 1.1004 | 1.1158 | -0.0153 | -0.0171 to -0.0136 | -0.0153 | shallower | 1.0134 | 1.0320 | -0.0186 | -0.0198 to -0.0164 | -0.0080 | narrower |
| 8 | both-c8 | 6,515,456 | full | 1.0768 | 1.0767 | +0.0001 | -0.0001 to +0.0004 | +0.0001 | narrower | 0.9841 | 0.9833 | +0.0008 | -0.0005 to +0.0025 | +0.0008 | narrower |

The gain from reuse grows as the chunks get fewer. Against the plain model that stores the
same chunks and applies each once, 8 modules reusing them are better by 0.260 at 1 chunk,
0.060 at 2 and 0.019 at 4 at the long budget (0.221, 0.039 and 0.015 at the first), and
level at 8, where nothing is reused; that comparison mostly measures depth, 8 applications
against N. Against the better plain model of equal storage, which may be wide and deep, the
fixed map still wins at every size below the full model, by 0.038 at 1 chunk, 0.015 at 2 and
0.008 at 4 at the long budget (0.053, 0.039 and 0.015 at the first): ALBERT-style sharing
gives the largest gain per stored weight and cycle sharing at 4 chunks the smallest, and the
longer budget widened the gain over the partner while narrowing the gain over the plain
curve, because tuned narrow plain models improved the most. The 2-chunk figure is the least
certain: its seeds range from -0.023 to -0.005 against the curve, and its rate was chosen by
a margin of 0.0004.

## Picks at validation against picks in training

Training samples each pick with Gumbel noise; the reported loss takes the highest-scoring
chunk. If the routers had not committed, the two would differ widely. Mean over seeds, long
budget:

| configuration | highest-scoring picks (reported) | picks sampled as in training |
|---|---|---|
| ff-routed | 1.0090 | 1.0102 |
| attn-routed | 1.0137 | 1.0155 |
| both-routed | 1.0322 | 1.0352 |
| both-routed-argmax | 1.0459 | 1.0459 |
| both-routed-keys | 1.0321 | 1.0345 |

## During training

Long budget: mean over seeds of validation loss on the first 2,048 validation
windows, to show whether the ordering at the end of the budget was still moving.

| configuration | step 4,000 | step 8,000 | step 12,000 | step 16,000 | step 20,000 | step 24,000 | step 28,000 | step 32,000 |
|---|---|---|---|---|---|---|---|---|
| full | 1.1941 | 1.1379 | 1.1062 | 1.0811 | 1.0549 | 1.0319 | 1.0127 | 1.0032 |
| plain-w96 | 1.3661 | 1.3057 | 1.2751 | 1.2531 | 1.2295 | 1.2089 | 1.1907 | 1.1829 |
| plain-w128 | 1.2915 | 1.2453 | 1.2173 | 1.1900 | 1.1621 | 1.1352 | 1.1117 | 1.1006 |
| plain-w160 | 1.2555 | 1.2095 | 1.1806 | 1.1531 | 1.1255 | 1.0978 | 1.0741 | 1.0635 |
| plain-w192 | 1.2213 | 1.1672 | 1.1368 | 1.1123 | 1.0862 | 1.0643 | 1.0448 | 1.0357 |
| plain-w224 | 1.2057 | 1.1508 | 1.1221 | 1.0952 | 1.0695 | 1.0471 | 1.0279 | 1.0182 |
| plain-l1 | 1.5115 | 1.4784 | 1.4573 | 1.4391 | 1.4205 | 1.4029 | 1.3876 | 1.3823 |
| plain-l2 | 1.2964 | 1.2511 | 1.2271 | 1.2069 | 1.1842 | 1.1647 | 1.1486 | 1.1412 |
| plain-l4 | 1.2340 | 1.1808 | 1.1520 | 1.1273 | 1.1036 | 1.0802 | 1.0625 | 1.0537 |
| plain-l6 | 1.2108 | 1.1545 | 1.1244 | 1.0997 | 1.0740 | 1.0502 | 1.0321 | 1.0235 |
| ff-routed | 1.2321 | 1.1707 | 1.1373 | 1.1098 | 1.0827 | 1.0592 | 1.0400 | 1.0300 |
| attn-routed | 1.2419 | 1.1793 | 1.1452 | 1.1177 | 1.0910 | 1.0661 | 1.0453 | 1.0355 |
| both-routed | 1.2727 | 1.2048 | 1.1670 | 1.1394 | 1.1101 | 1.0852 | 1.0645 | 1.0547 |
| both-routed-argmax | 1.2988 | 1.2272 | 1.1871 | 1.1573 | 1.1269 | 1.1026 | 1.0778 | 1.0686 |
| both-routed-keys | 1.2689 | 1.2004 | 1.1645 | 1.1356 | 1.1076 | 1.0841 | 1.0632 | 1.0537 |
| both-c1 | 1.3212 | 1.2677 | 1.2380 | 1.2131 | 1.1892 | 1.1671 | 1.1499 | 1.1414 |
| both-c2 | 1.2701 | 1.2052 | 1.1705 | 1.1441 | 1.1216 | 1.1025 | 1.0874 | 1.0803 |
| both | 1.2228 | 1.1680 | 1.1386 | 1.1129 | 1.0865 | 1.0637 | 1.0443 | 1.0346 |
| both-c8 | 1.1946 | 1.1377 | 1.1089 | 1.0834 | 1.0559 | 1.0339 | 1.0137 | 1.0054 |

## How much picks vary by input

Measured on the validation split with the picks inference makes. For each module, the share
of tokens whose pick is not that module's most common pick says how much the pick depends on
the input: 0 means the module always picks the same chunk, 0.75 is the most four chunks
allow. The table gives the mean of that share over modules and seeds, its lowest value in any
module of any seed, and the mean probability the router's softmax gives the chunk it picks
(0.25 is indifference, 1 is certainty), at both budgets.

| configuration | bank | off the common pick, mean, 8,000 steps | lowest module, 8,000 steps | router probability, 8,000 steps | off the common pick, mean, 32,000 steps | lowest module, 32,000 steps | router probability, 32,000 steps |
|---|---|---|---|---|---|---|---|
| ff-routed | feed-forward | 0.63 | 0.20 | 0.94 | 0.69 | 0.48 | 0.95 |
| attn-routed | attention | 0.44 | 0.28 | 0.87 | 0.40 | 0.00 | 0.82 |
| both-routed | feed-forward | 0.52 | 0.00 | 0.91 | 0.54 | 0.00 | 0.95 |
| both-routed | attention | 0.49 | 0.12 | 0.88 | 0.48 | 0.01 | 0.85 |
| both-routed-argmax | feed-forward | 0.59 | 0.34 | 0.54 | 0.63 | 0.00 | 0.56 |
| both-routed-argmax | attention | 0.52 | 0.31 | 0.60 | 0.59 | 0.35 | 0.51 |
| both-routed-keys | feed-forward | 0.54 | 0.00 | 0.91 | 0.56 | 0.00 | 0.96 |
| both-routed-keys | attention | 0.51 | 0.34 | 0.89 | 0.44 | 0.00 | 0.90 |

The tables below are the long budget in full. The first column of numbers has one entry per
module, first module to last: the share of tokens off that module's most common pick. The
next has the router's mean probability for its pick. The usage columns pool all modules;
evenness is the entropy of usage divided by its maximum (1 is even).

### Feed-forward routed

| bank | seed | share of tokens off the module's most common pick, per module | router's mean probability for its pick, per module | share of all picks, per chunk | usage evenness |
|---|---|---|---|---|---|
| feed-forward | 0 | 0.57 0.68 0.68 0.72 0.69 0.70 0.67 0.70 | 1.00 0.98 0.96 0.93 0.90 0.93 0.93 0.90 | 0.27 0.27 0.20 0.26 | 0.99 |
| feed-forward | 1 | 0.48 0.70 0.69 0.70 0.71 0.73 0.74 0.73 | 1.00 0.99 0.97 0.95 0.93 0.92 0.94 0.92 | 0.21 0.27 0.24 0.27 | 1.00 |
| feed-forward | 2 | 0.72 0.68 0.71 0.70 0.71 0.70 0.70 0.70 | 1.00 0.98 0.96 0.95 0.94 0.93 0.94 0.94 | 0.29 0.24 0.19 0.29 | 0.99 |

### Attention routed

| bank | seed | share of tokens off the module's most common pick, per module | router's mean probability for its pick, per module | share of all picks, per chunk | usage evenness |
|---|---|---|---|---|---|
| attention | 0 | 0.02 0.02 0.56 0.19 0.62 0.67 0.64 0.64 | 0.94 0.52 0.53 0.90 0.82 0.94 0.95 0.93 | 0.09 0.43 0.23 0.25 | 0.91 |
| attention | 1 | 0.01 0.27 0.26 0.43 0.28 0.63 0.62 0.63 | 0.94 0.57 0.75 0.77 0.91 0.96 0.95 0.93 | 0.08 0.53 0.33 0.06 | 0.77 |
| attention | 2 | 0.00 0.09 0.44 0.24 0.33 0.72 0.63 0.64 | 0.81 0.52 0.57 0.92 0.89 0.90 0.94 0.93 | 0.26 0.45 0.08 0.21 | 0.89 |

### Both routed

| bank | seed | share of tokens off the module's most common pick, per module | router's mean probability for its pick, per module | share of all picks, per chunk | usage evenness |
|---|---|---|---|---|---|
| feed-forward | 0 | 0.00 0.62 0.64 0.62 0.61 0.61 0.60 0.59 | 1.00 0.91 0.94 0.93 0.94 0.94 0.93 0.91 | 0.21 0.23 0.34 0.22 | 0.99 |
| feed-forward | 1 | 0.00 0.51 0.62 0.63 0.64 0.66 0.66 0.68 | 1.00 0.95 0.96 0.95 0.95 0.94 0.94 0.91 | 0.31 0.25 0.17 0.26 | 0.98 |
| feed-forward | 2 | 0.15 0.55 0.59 0.59 0.58 0.59 0.59 0.58 | 1.00 0.94 0.94 0.94 0.95 0.95 0.95 0.93 | 0.37 0.15 0.25 0.24 | 0.96 |
| attention | 0 | 0.01 0.51 0.36 0.58 0.59 0.59 0.55 0.60 | 0.90 0.60 0.88 0.89 0.91 0.92 0.91 0.88 | 0.08 0.47 0.12 0.34 | 0.85 |
| attention | 1 | 0.02 0.08 0.55 0.52 0.61 0.71 0.68 0.71 | 0.72 0.63 0.86 0.93 0.92 0.91 0.89 0.86 | 0.15 0.40 0.32 0.12 | 0.92 |
| attention | 2 | 0.16 0.11 0.47 0.57 0.64 0.64 0.67 0.68 | 0.57 0.68 0.90 0.93 0.93 0.92 0.90 0.86 | 0.46 0.14 0.31 0.09 | 0.88 |

### Both routed, no sampling noise

| bank | seed | share of tokens off the module's most common pick, per module | router's mean probability for its pick, per module | share of all picks, per chunk | usage evenness |
|---|---|---|---|---|---|
| feed-forward | 0 | 0.00 0.63 0.68 0.71 0.71 0.68 0.61 0.61 | 0.49 0.42 0.55 0.55 0.56 0.57 0.60 0.65 | 0.30 0.23 0.23 0.24 | 1.00 |
| feed-forward | 1 | 0.43 0.68 0.66 0.69 0.69 0.68 0.69 0.70 | 0.50 0.46 0.56 0.57 0.59 0.60 0.59 0.64 | 0.24 0.29 0.20 0.27 | 0.99 |
| feed-forward | 2 | 0.36 0.68 0.74 0.71 0.68 0.68 0.67 0.67 | 0.46 0.46 0.57 0.60 0.59 0.59 0.59 0.63 | 0.25 0.25 0.21 0.28 | 1.00 |
| attention | 0 | 0.59 0.60 0.65 0.54 0.58 0.63 0.65 0.70 | 0.25 0.31 0.43 0.65 0.65 0.62 0.60 0.58 | 0.38 0.20 0.20 0.22 | 0.97 |
| attention | 1 | 0.50 0.35 0.47 0.68 0.63 0.67 0.57 0.61 | 0.25 0.34 0.45 0.62 0.64 0.63 0.62 0.58 | 0.19 0.33 0.25 0.24 | 0.99 |
| attention | 2 | 0.55 0.52 0.50 0.62 0.70 0.70 0.56 0.60 | 0.25 0.32 0.47 0.57 0.62 0.62 0.67 0.58 | 0.20 0.30 0.22 0.28 | 0.99 |

### Both routed, key per chunk

| bank | seed | share of tokens off the module's most common pick, per module | router's mean probability for its pick, per module | share of all picks, per chunk | usage evenness |
|---|---|---|---|---|---|
| feed-forward | 0 | 0.00 0.51 0.58 0.60 0.60 0.59 0.58 0.58 | 1.00 0.96 0.96 0.96 0.96 0.95 0.95 0.94 | 0.22 0.19 0.22 0.37 | 0.97 |
| feed-forward | 1 | 0.00 0.62 0.69 0.71 0.69 0.66 0.65 0.65 | 0.87 0.97 0.96 0.96 0.95 0.96 0.96 0.94 | 0.33 0.15 0.26 0.26 | 0.97 |
| feed-forward | 2 | 0.00 0.59 0.68 0.67 0.68 0.68 0.69 0.70 | 1.00 0.98 0.97 0.96 0.96 0.96 0.95 0.93 | 0.41 0.15 0.25 0.19 | 0.94 |
| attention | 0 | 0.01 0.00 0.18 0.51 0.56 0.59 0.67 0.66 | 0.99 1.00 0.96 0.95 0.93 0.92 0.91 0.87 | 0.09 0.52 0.13 0.26 | 0.85 |
| attention | 1 | 0.38 0.01 0.52 0.60 0.58 0.60 0.67 0.68 | 0.53 0.64 0.81 0.95 0.95 0.94 0.91 0.87 | 0.11 0.34 0.46 0.09 | 0.85 |
| attention | 2 | 0.00 0.00 0.21 0.61 0.57 0.60 0.62 0.58 | 0.99 1.00 0.95 0.97 0.96 0.94 0.91 0.86 | 0.58 0.06 0.23 0.13 | 0.78 |

## Per configuration

Long budget:

| configuration | learning rate | stored weights | mean loss | seed sd | lowest | highest |
|---|---|---|---|---|---|---|
| full | 0.002 | 6,515,456 | 0.9833 | 0.0012 | 0.9819 | 0.9843 |
| plain-w96 | 0.002 | 968,896 | 1.1599 | 0.0010 | 1.1587 | 1.1606 |
| plain-w128 | 0.004 | 1,684,992 | 1.0779 | 0.0060 | 1.0719 | 1.0838 |
| plain-w160 | 0.004 | 2,597,696 | 1.0413 | 0.0017 | 1.0399 | 1.0432 |
| plain-w192 | 0.002 | 3,707,008 | 1.0138 | 0.0013 | 1.0125 | 1.0152 |
| plain-w224 | 0.002 | 5,012,928 | 0.9980 | 0.0038 | 0.9946 | 1.0021 |
| plain-l1 | 0.002 | 987,136 | 1.3775 | 0.0013 | 1.3764 | 1.3790 |
| plain-l2 | 0.002 | 1,776,896 | 1.1184 | 0.0004 | 1.1180 | 1.1188 |
| plain-l4 | 0.002 | 3,356,416 | 1.0320 | 0.0013 | 1.0309 | 1.0334 |
| plain-l6 | 0.002 | 4,935,936 | 1.0019 | 0.0022 | 1.0002 | 1.0043 |
| ff-routed | 0.002 | 4,430,404 | 1.0090 | 0.0014 | 1.0074 | 1.0099 |
| attn-routed | 0.002 | 5,480,004 | 1.0137 | 0.0032 | 1.0117 | 1.0174 |
| both-routed | 0.002 | 3,394,952 | 1.0322 | 0.0013 | 1.0312 | 1.0336 |
| both-routed-argmax | 0.002 | 3,394,952 | 1.0459 | 0.0021 | 1.0446 | 1.0483 |
| both-routed-keys | 0.002 | 3,398,016 | 1.0321 | 0.0022 | 1.0304 | 1.0346 |
| both-c1 | 0.002 | 994,304 | 1.1177 | 0.0008 | 1.1168 | 1.1184 |
| both-c2 | 0.001 | 1,783,040 | 1.0583 | 0.0039 | 1.0548 | 1.0625 |
| both | 0.002 | 3,360,512 | 1.0134 | 0.0012 | 1.0122 | 1.0145 |
| both-c8 | 0.002 | 6,515,456 | 0.9841 | 0.0008 | 0.9832 | 0.9847 |

First budget:

| configuration | learning rate | stored weights | mean loss | seed sd | lowest | highest |
|---|---|---|---|---|---|---|
| full | 0.001 | 6,515,456 | 1.0767 | 0.0021 | 1.0744 | 1.0784 |
| plain-w96 | 0.001 | 968,896 | 1.2616 | 0.0040 | 1.2569 | 1.2640 |
| plain-w128 | 0.001 | 1,684,992 | 1.1939 | 0.0067 | 1.1867 | 1.2000 |
| plain-w160 | 0.001 | 2,597,696 | 1.1544 | 0.0043 | 1.1503 | 1.1589 |
| plain-w192 | 0.001 | 3,707,008 | 1.1177 | 0.0027 | 1.1146 | 1.1194 |
| plain-w224 | 0.001 | 5,012,928 | 1.0974 | 0.0056 | 1.0915 | 1.1027 |
| plain-l1 | 0.001 | 987,136 | 1.4265 | 0.0017 | 1.4254 | 1.4285 |
| plain-l2 | 0.001 | 1,776,896 | 1.1775 | 0.0025 | 1.1750 | 1.1799 |
| plain-l4 | 0.001 | 3,356,416 | 1.1158 | 0.0052 | 1.1113 | 1.1214 |
| plain-l6 | 0.001 | 4,935,936 | 1.0952 | 0.0080 | 1.0864 | 1.1021 |
| ff-routed | 0.001 | 4,430,404 | 1.0977 | 0.0047 | 1.0923 | 1.1011 |
| attn-routed | 0.001 | 5,480,004 | 1.1146 | 0.0024 | 1.1119 | 1.1166 |
| both-routed | 0.001 | 3,394,952 | 1.1452 | 0.0041 | 1.1409 | 1.1492 |
| both-routed-argmax | 0.001 | 3,394,952 | 1.1581 | 0.0024 | 1.1553 | 1.1596 |
| both-routed-keys | 0.001 | 3,398,016 | 1.1506 | 0.0088 | 1.1429 | 1.1602 |
| both-c1 | 0.001 | 994,304 | 1.2054 | 0.0056 | 1.1996 | 1.2107 |
| both-c2 | 0.001 | 1,783,040 | 1.1384 | 0.0073 | 1.1313 | 1.1459 |
| both | 0.001 | 3,360,512 | 1.1004 | 0.0049 | 1.0975 | 1.1061 |
| both-c8 | 0.001 | 6,515,456 | 1.0768 | 0.0023 | 1.0743 | 1.0788 |

## Every run

Both experiments and the learning-rate sweep, from the run files.

| configuration | seed | steps | learning rate | stored weights | final validation loss | held-out loss | training seconds |
|---|---|---|---|---|---|---|---|
| attn-l16-modern | 0 | 128,000 | 0.002 | 9,598,784 | 0.9202 | 0.9202 | 56606 |
| attn-l16-modern | 1 | 128,000 | 0.002 | 9,598,784 | 0.9205 | 0.9201 | 38025 |
| attn-l16-modern | 2 | 128,000 | 0.002 | 9,598,784 | 0.9214 | 0.9196 | 42722 |
| both-c12-l16-modern | 0 | 128,000 | 0.001 | 9,602,544 | 0.9271 | 0.9249 | 32225 |
| both-c12-l16-modern | 0 | 128,000 | 0.002 | 9,602,544 | 0.9223 | 0.9187 | 50320 |
| both-c12-l16-modern | 0 | 128,000 | 0.004 | 9,602,544 | 0.9282 | 0.9245 | 62637 |
| l16-modern | 0 | 128,000 | 0.0005 | 12,756,800 | 0.9462 | 0.9506 | 41033 |
| l16-modern | 0 | 128,000 | 0.001 | 12,756,800 | 0.9310 | 0.9339 | 36807 |
| l16-modern | 1 | 128,000 | 0.001 | 12,756,800 | 0.9278 | 0.9283 | 26827 |
| l16-modern | 2 | 128,000 | 0.001 | 12,756,800 | 0.9313 | 0.9338 | 28401 |
| l16-modern | 0 | 128,000 | 0.002 | 12,756,800 | 0.9236 | 0.9225 | 24881 |
| l16-modern | 1 | 128,000 | 0.002 | 12,756,800 | 0.9194 | 0.9172 | 43004 |
| l16-modern | 2 | 128,000 | 0.002 | 12,756,800 | 0.9255 | 0.9239 | 42401 |
| attn-c1 | 0 | 32,000 | 0.001 | 4,673,280 | 1.0275 | 1.0203 | 2133 |
| attn-c1 | 0 | 32,000 | 0.002 | 4,673,280 | 0.9990 | 0.9899 | 2125 |
| attn-c1 | 1 | 32,000 | 0.002 | 4,673,280 | 0.9998 | 0.9939 | 2410 |
| attn-c1 | 2 | 32,000 | 0.002 | 4,673,280 | 1.0008 | 0.9956 | 2336 |
| attn-c1 | 0 | 32,000 | 0.004 | 4,673,280 | 1.0024 | 0.9931 | 2318 |
| attn-c1-modern | 0 | 32,000 | 0.001 | 4,602,016 | 0.9963 | 0.9945 | 3740 |
| attn-c1-modern | 0 | 32,000 | 0.002 | 4,602,016 | 0.9922 | 0.9864 | 3625 |
| attn-c1-modern | 1 | 32,000 | 0.002 | 4,602,016 | 0.9923 | 0.9879 | 6473 |
| attn-c1-modern | 2 | 32,000 | 0.002 | 4,602,016 | 0.9951 | 0.9906 | 11348 |
| attn-c2 | 0 | 32,000 | 0.001 | 4,936,448 | 1.0011 | 0.9965 | 2795 |
| attn-c2 | 0 | 32,000 | 0.002 | 4,936,448 | 0.9897 | 0.9817 | 2164 |
| attn-c2 | 1 | 32,000 | 0.002 | 4,936,448 | 0.9919 | 0.9853 | 2532 |
| attn-c2 | 2 | 32,000 | 0.002 | 4,936,448 | 0.9923 | 0.9850 | 2325 |
| attn-c2 | 0 | 32,000 | 0.004 | 4,936,448 | 0.9985 | 0.9907 | 4314 |
| attn-c2-modern | 0 | 32,000 | 0.001 | 4,865,184 | 0.9814 | 0.9772 | 3466 |
| attn-c2-modern | 1 | 32,000 | 0.001 | 4,865,184 | 0.9814 | 0.9770 | 3452 |
| attn-c2-modern | 2 | 32,000 | 0.001 | 4,865,184 | 0.9813 | 0.9793 | 3656 |
| attn-c2-modern | 0 | 32,000 | 0.002 | 4,865,184 | 0.9833 | 0.9796 | 3350 |
| attn-c3-l12-modern | 0 | 32,000 | 0.001 | 7,231,984 | 0.9595 | 0.9568 | 7885 |
| attn-c3-l12-modern | 0 | 32,000 | 0.002 | 7,231,984 | 0.9588 | 0.9549 | 6326 |
| attn-c3-l12-modern | 1 | 32,000 | 0.002 | 7,231,984 | 0.9573 | 0.9543 | 8493 |
| attn-c3-l12-modern | 2 | 32,000 | 0.002 | 7,231,984 | 0.9594 | 0.9540 | 10924 |
| attn-l16-modern | 0 | 32,000 | 0.001 | 9,598,784 | 0.9443 | 0.9428 | 7031 |
| attn-l16-modern | 0 | 32,000 | 0.002 | 9,598,784 | 0.9442 | 0.9424 | 7027 |
| attn-l16-modern | 1 | 32,000 | 0.002 | 9,598,784 | 0.9455 | 0.9441 | 8348 |
| attn-l16-modern | 2 | 32,000 | 0.002 | 9,598,784 | 0.9432 | 0.9413 | 8082 |
| attn-l16-modern | 0 | 32,000 | 0.004 | 9,598,784 | 0.9519 | 0.9475 | 8682 |
| attn | 0 | 32,000 | 0.001 | 5,462,784 | 1.0002 | 0.9925 | 1939 |
| attn | 0 | 32,000 | 0.002 | 5,462,784 | 0.9880 | 0.9810 | 2227 |
| attn | 1 | 32,000 | 0.002 | 5,462,784 | 0.9875 | 0.9817 | 2186 |
| attn | 2 | 32,000 | 0.002 | 5,462,784 | 0.9875 | 0.9813 | 2528 |
| attn | 0 | 32,000 | 0.004 | 5,462,784 | 0.9917 | 0.9831 | 1968 |
| attn-movable-c2-modern | 0 | 32,000 | 0.001 | 4,865,184 | 0.9815 | 0.9787 | 4871 |
| attn-movable-c2-modern | 1 | 32,000 | 0.001 | 4,865,184 | 0.9815 | 0.9768 | 4219 |
| attn-movable-c2-modern | 2 | 32,000 | 0.001 | 4,865,184 | 0.9816 | 0.9785 | 4066 |
| attn-routed | 0 | 32,000 | 0.001 | 5,480,004 | 1.0163 |  | 5024 |
| attn-routed | 0 | 32,000 | 0.002 | 5,480,004 | 1.0117 |  | 3851 |
| attn-routed | 1 | 32,000 | 0.002 | 5,480,004 | 1.0119 |  | 5449 |
| attn-routed | 2 | 32,000 | 0.002 | 5,480,004 | 1.0174 |  | 3644 |
| both-c1 | 0 | 32,000 | 0.001 | 994,304 | 1.1267 |  | 1604 |
| both-c1 | 0 | 32,000 | 0.002 | 994,304 | 1.1184 |  | 1725 |
| both-c1 | 1 | 32,000 | 0.002 | 994,304 | 1.1178 |  | 1622 |
| both-c1 | 2 | 32,000 | 0.002 | 994,304 | 1.1168 |  | 1693 |
| both-c1 | 0 | 32,000 | 0.004 | 994,304 | 1.1207 |  | 1754 |
| both-c1-r24 | 0 | 32,000 | 0.001 | 1,780,736 | 1.0790 |  | 2827 |
| both-c1-r24 | 0 | 32,000 | 0.002 | 1,780,736 | 1.0642 |  | 2520 |
| both-c1-r24 | 1 | 32,000 | 0.002 | 1,780,736 | 1.0658 |  | 2721 |
| both-c1-r24 | 2 | 32,000 | 0.002 | 1,780,736 | 1.0648 |  | 2748 |
| both-c1-r24 | 0 | 32,000 | 0.004 | 1,780,736 | 1.0694 |  | 2870 |
| both-c12-l16-modern | 0 | 32,000 | 0.001 | 9,602,544 | 0.9521 | 0.9492 | 8201 |
| both-c12-l16-modern | 0 | 32,000 | 0.002 | 9,602,544 | 0.9491 | 0.9461 | 8740 |
| both-c12-l16-modern | 1 | 32,000 | 0.002 | 9,602,544 | 0.9471 | 0.9422 | 8405 |
| both-c12-l16-modern | 2 | 32,000 | 0.002 | 9,602,544 | 0.9506 | 0.9484 | 8958 |
| both-c12-l16-modern | 0 | 32,000 | 0.004 | 9,602,544 | 0.9499 | 0.9453 | 9983 |
| both-c2 | 0 | 32,000 | 0.0005 | 1,783,040 | 1.0752 |  | 1765 |
| both-c2 | 0 | 32,000 | 0.001 | 1,783,040 | 1.0548 |  | 1792 |
| both-c2 | 1 | 32,000 | 0.001 | 1,783,040 | 1.0577 |  | 1731 |
| both-c2 | 2 | 32,000 | 0.001 | 1,783,040 | 1.0625 |  | 2168 |
| both-c2 | 0 | 32,000 | 0.002 | 1,783,040 | 1.0553 |  | 1778 |
| both-c6-modern | 0 | 32,000 | 0.001 | 4,867,064 | 0.9879 | 0.9824 | 3821 |
| both-c6-modern | 0 | 32,000 | 0.002 | 4,867,064 | 0.9859 | 0.9820 | 6020 |
| both-c6-modern | 1 | 32,000 | 0.002 | 4,867,064 | 0.9872 | 0.9810 | 3978 |
| both-c6-modern | 2 | 32,000 | 0.002 | 4,867,064 | 0.9811 | 0.9775 | 4520 |
| both-c8 | 0 | 32,000 | 0.002 | 6,515,456 | 0.9845 |  | 2059 |
| both-c8 | 1 | 32,000 | 0.002 | 6,515,456 | 0.9847 |  | 2103 |
| both-c8 | 2 | 32,000 | 0.002 | 6,515,456 | 0.9832 |  | 2487 |
| both-c9-l12-modern | 0 | 32,000 | 0.001 | 7,234,804 | 0.9655 | 0.9642 | 11864 |
| both-c9-l12-modern | 0 | 32,000 | 0.002 | 7,234,804 | 0.9621 | 0.9566 | 6765 |
| both-c9-l12-modern | 1 | 32,000 | 0.002 | 7,234,804 | 0.9620 | 0.9574 | 7716 |
| both-c9-l12-modern | 2 | 32,000 | 0.002 | 7,234,804 | 0.9611 | 0.9563 | 13490 |
| both-drawn-d1-modern | 0 | 32,000 | 0.002 | 3,289,936 | 1.0199 |  | 3390 |
| both-drawn-d1-modern | 1 | 32,000 | 0.002 | 3,289,936 | 1.0219 |  | 3373 |
| both-drawn-d1-modern | 2 | 32,000 | 0.002 | 3,289,936 | 1.0206 |  | 3464 |
| both-drawn-d2-modern | 0 | 32,000 | 0.002 | 3,289,936 | 1.0124 |  | 3366 |
| both-drawn-d2-modern | 1 | 32,000 | 0.002 | 3,289,936 | 1.0143 |  | 3456 |
| both-drawn-d2-modern | 2 | 32,000 | 0.002 | 3,289,936 | 1.0107 |  | 3456 |
| both-drawn-d3-modern | 0 | 32,000 | 0.002 | 3,289,936 | 1.0040 |  | 3380 |
| both-drawn-d3-modern | 1 | 32,000 | 0.002 | 3,289,936 | 1.0014 |  | 3531 |
| both-drawn-d3-modern | 2 | 32,000 | 0.002 | 3,289,936 | 1.0036 |  | 3710 |
| both-drawn-d4-modern | 0 | 32,000 | 0.002 | 3,289,936 | 1.0004 |  | 3620 |
| both-drawn-d4-modern | 1 | 32,000 | 0.002 | 3,289,936 | 1.0014 |  | 3580 |
| both-drawn-d4-modern | 2 | 32,000 | 0.002 | 3,289,936 | 1.0014 |  | 3614 |
| both-ends-modern | 0 | 32,000 | 0.002 | 3,289,936 | 1.0167 |  | 3430 |
| both-ends-modern | 1 | 32,000 | 0.002 | 3,289,936 | 1.0168 |  | 3544 |
| both-ends-modern | 2 | 32,000 | 0.002 | 3,289,936 | 1.0135 |  | 3664 |
| both-fitted | 0 | 32,000 | 0.001 | 3,360,512 | 1.0385 | 1.0291 | 2519 |
| both-fitted | 0 | 32,000 | 0.002 | 3,360,512 | 1.0234 | 1.0160 | 5774 |
| both-fitted | 0 | 32,000 | 0.004 | 3,360,512 | 1.0229 | 1.0131 | 2734 |
| both-fitted | 1 | 32,000 | 0.004 | 3,360,512 | 1.0226 | 1.0131 | 4678 |
| both-fitted | 2 | 32,000 | 0.004 | 3,360,512 | 1.0204 | 1.0101 | 3549 |
| both-fitted | 0 | 32,000 | 0.008 | 3,360,512 | 1.0455 | 1.0324 | 2857 |
| both-freed | 0 | 32,000 | 0.001 | 3,394,952 | 1.0348 |  | 5034 |
| both-freed | 0 | 32,000 | 0.002 | 3,394,952 | 1.0311 |  | 4956 |
| both-freed | 1 | 32,000 | 0.002 | 3,394,952 | 1.0279 |  | 4899 |
| both-freed | 2 | 32,000 | 0.002 | 3,394,952 | 1.0371 |  | 4856 |
| both-frozen-picks | 0 | 32,000 | 0.001 | 3,394,952 | 1.0643 |  | 3362 |
| both-frozen-picks | 0 | 32,000 | 0.002 | 3,394,952 | 1.0594 |  | 3116 |
| both-frozen-picks | 1 | 32,000 | 0.002 | 3,394,952 | 1.0763 |  | 3459 |
| both-frozen-picks | 2 | 32,000 | 0.002 | 3,394,952 | 1.0692 |  | 3198 |
| both-held | 0 | 32,000 | 0.0005 | 3,394,952 | 1.0580 |  | 6193 |
| both-held | 0 | 32,000 | 0.001 | 3,394,952 | 1.0324 |  | 6000 |
| both-held | 1 | 32,000 | 0.001 | 3,394,952 | 1.0372 |  | 6174 |
| both-held | 2 | 32,000 | 0.001 | 3,394,952 | 1.0342 |  | 6421 |
| both-held | 0 | 32,000 | 0.002 | 3,394,952 | 1.0395 |  | 6055 |
| both-kept | 0 | 32,000 | 0.001 | 3,394,952 | 1.0632 |  | 6278 |
| both-kept | 0 | 32,000 | 0.002 | 3,394,952 | 1.0547 |  | 6159 |
| both-kept | 1 | 32,000 | 0.002 | 3,394,952 | 1.0720 |  | 7152 |
| both-kept | 2 | 32,000 | 0.002 | 3,394,952 | 1.0586 |  | 6208 |
| both-kept | 0 | 32,000 | 0.004 | 3,394,952 | 1.0729 |  | 7409 |
| both-l16-modern | 0 | 32,000 | 0.001 | 3,294,032 | 0.9859 |  | 7590 |
| both-l16-modern | 0 | 32,000 | 0.002 | 3,294,032 | 0.9861 |  | 7456 |
| both | 0 | 32,000 | 0.001 | 3,360,512 | 1.0167 |  | 1868 |
| both | 0 | 32,000 | 0.002 | 3,360,512 | 1.0122 |  | 1852 |
| both | 1 | 32,000 | 0.002 | 3,360,512 | 1.0136 |  | 1743 |
| both | 2 | 32,000 | 0.002 | 3,360,512 | 1.0145 |  | 2197 |
| both-modern | 0 | 32,000 | 0.001 | 3,289,936 | 1.0005 |  | 3679 |
| both-modern | 0 | 32,000 | 0.002 | 3,289,936 | 0.9989 |  | 3570 |
| both-modern | 1 | 32,000 | 0.002 | 3,289,936 | 1.0044 |  | 3573 |
| both-modern | 2 | 32,000 | 0.002 | 3,289,936 | 1.0003 |  | 3532 |
| both-routed-argmax | 0 | 32,000 | 0.001 | 3,394,952 | 1.0593 |  | 5772 |
| both-routed-argmax | 0 | 32,000 | 0.002 | 3,394,952 | 1.0483 |  | 5771 |
| both-routed-argmax | 1 | 32,000 | 0.002 | 3,394,952 | 1.0446 |  | 5803 |
| both-routed-argmax | 2 | 32,000 | 0.002 | 3,394,952 | 1.0449 |  | 5827 |
| both-routed-argmax | 0 | 32,000 | 0.004 | 3,394,952 | 1.2190 |  | 5767 |
| both-routed-keys | 0 | 32,000 | 0.001 | 3,398,016 | 1.0477 |  | 5745 |
| both-routed-keys | 0 | 32,000 | 0.002 | 3,398,016 | 1.0346 |  | 5717 |
| both-routed-keys | 1 | 32,000 | 0.002 | 3,398,016 | 1.0304 |  | 10529 |
| both-routed-keys | 2 | 32,000 | 0.002 | 3,398,016 | 1.0312 |  | 5773 |
| both-routed-keys | 0 | 32,000 | 0.004 | 3,398,016 | 1.0362 |  | 5720 |
| both-routed | 0 | 32,000 | 0.001 | 3,394,952 | 1.0394 |  | 7041 |
| both-routed | 0 | 32,000 | 0.002 | 3,394,952 | 1.0316 |  | 5788 |
| both-routed | 1 | 32,000 | 0.002 | 3,394,952 | 1.0336 |  | 5865 |
| both-routed | 2 | 32,000 | 0.002 | 3,394,952 | 1.0312 |  | 5859 |
| both-routed | 0 | 32,000 | 0.004 | 3,394,952 | 1.0366 |  | 6741 |
| both-stopped-router | 0 | 32,000 | 0.001 | 3,394,952 | 1.0419 |  | 5756 |
| both-stopped-router | 0 | 32,000 | 0.002 | 3,394,952 | 1.0320 |  | 5768 |
| both-stopped-router | 1 | 32,000 | 0.002 | 3,394,952 | 1.0366 |  | 5780 |
| both-stopped-router | 2 | 32,000 | 0.002 | 3,394,952 | 1.0323 |  | 5777 |
| both-stopped-router | 0 | 32,000 | 0.004 | 3,394,952 | 1.0397 |  | 5846 |
| ff | 0 | 32,000 | 0.001 | 4,413,184 | 1.0096 | 1.0033 | 2685 |
| ff | 0 | 32,000 | 0.002 | 4,413,184 | 1.0041 | 0.9954 | 2240 |
| ff | 1 | 32,000 | 0.002 | 4,413,184 | 1.0055 | 0.9972 | 1646 |
| ff | 2 | 32,000 | 0.002 | 4,413,184 | 1.0037 | 0.9964 | 1626 |
| ff | 0 | 32,000 | 0.004 | 4,413,184 | 1.0118 | 1.0029 | 1645 |
| ff-routed | 0 | 32,000 | 0.001 | 4,430,404 | 1.0123 |  | 3709 |
| ff-routed | 0 | 32,000 | 0.002 | 4,430,404 | 1.0098 |  | 8366 |
| ff-routed | 1 | 32,000 | 0.002 | 4,430,404 | 1.0099 |  | 3872 |
| ff-routed | 2 | 32,000 | 0.002 | 4,430,404 | 1.0074 |  | 3728 |
| full | 0 | 32,000 | 0.001 | 6,515,456 | 1.0003 |  | 2008 |
| full | 0 | 32,000 | 0.002 | 6,515,456 | 0.9819 |  | 2089 |
| full | 1 | 32,000 | 0.002 | 6,515,456 | 0.9843 |  | 1569 |
| full | 2 | 32,000 | 0.002 | 6,515,456 | 0.9837 |  | 1509 |
| full | 0 | 32,000 | 0.004 | 6,515,456 | 0.9840 |  | 1865 |
| l16-modern | 0 | 32,000 | 0.0005 | 12,756,800 | 0.9516 | 0.9521 | 8348 |
| l16-modern | 0 | 32,000 | 0.001 | 12,756,800 | 0.9507 | 0.9475 | 7023 |
| l16-modern | 1 | 32,000 | 0.001 | 12,756,800 | 0.9483 | 0.9482 | 6756 |
| l16-modern | 2 | 32,000 | 0.001 | 12,756,800 | 0.9497 | 0.9475 | 7004 |
| l16-modern | 0 | 32,000 | 0.002 | 12,756,800 | 0.9534 | 0.9503 | 6994 |
| modern | 0 | 32,000 | 0.001 | 6,444,192 | 0.9835 |  | 3134 |
| modern | 1 | 32,000 | 0.001 | 6,444,192 | 0.9827 |  | 3109 |
| modern | 2 | 32,000 | 0.001 | 6,444,192 | 0.9794 |  | 3115 |
| modern | 0 | 32,000 | 0.002 | 6,444,192 | 0.9852 |  | 3533 |
| plain-l1 | 0 | 32,000 | 0.001 | 987,136 | 1.3788 |  | 254 |
| plain-l1 | 0 | 32,000 | 0.002 | 987,136 | 1.3764 |  | 252 |
| plain-l1 | 1 | 32,000 | 0.002 | 987,136 | 1.3771 |  | 302 |
| plain-l1 | 2 | 32,000 | 0.002 | 987,136 | 1.3790 |  | 252 |
| plain-l2 | 0 | 32,000 | 0.001 | 1,776,896 | 1.1195 |  | 439 |
| plain-l2 | 0 | 32,000 | 0.002 | 1,776,896 | 1.1182 |  | 538 |
| plain-l2 | 1 | 32,000 | 0.002 | 1,776,896 | 1.1188 |  | 454 |
| plain-l2 | 2 | 32,000 | 0.002 | 1,776,896 | 1.1180 |  | 428 |
| plain-l4 | 0 | 32,000 | 0.001 | 3,356,416 | 1.0388 |  | 901 |
| plain-l4 | 0 | 32,000 | 0.002 | 3,356,416 | 1.0317 |  | 822 |
| plain-l4 | 1 | 32,000 | 0.002 | 3,356,416 | 1.0334 |  | 801 |
| plain-l4 | 2 | 32,000 | 0.002 | 3,356,416 | 1.0309 |  | 784 |
| plain-l4 | 0 | 32,000 | 0.004 | 3,356,416 | 1.0372 |  | 867 |
| plain-l4-modern | 0 | 32,000 | 0.0005 | 3,287,888 | 1.0500 |  | 1673 |
| plain-l4-modern | 0 | 32,000 | 0.001 | 3,287,888 | 1.0414 |  | 1631 |
| plain-l4-modern | 1 | 32,000 | 0.001 | 3,287,888 | 1.0466 |  | 1746 |
| plain-l4-modern | 2 | 32,000 | 0.001 | 3,287,888 | 1.0329 |  | 1723 |
| plain-l4-modern | 0 | 32,000 | 0.002 | 3,287,888 | 1.0417 |  | 1679 |
| plain-l6 | 0 | 32,000 | 0.001 | 4,935,936 | 1.0215 |  | 1150 |
| plain-l6 | 0 | 32,000 | 0.002 | 4,935,936 | 1.0043 |  | 1146 |
| plain-l6 | 1 | 32,000 | 0.002 | 4,935,936 | 1.0002 |  | 1161 |
| plain-l6 | 2 | 32,000 | 0.002 | 4,935,936 | 1.0011 |  | 1251 |
| plain-l6 | 0 | 32,000 | 0.004 | 4,935,936 | 1.0072 |  | 1151 |
| plain-w128 | 0 | 32,000 | 0.001 | 1,684,992 | 1.1100 |  | 1124 |
| plain-w128 | 0 | 32,000 | 0.002 | 1,684,992 | 1.1017 |  | 1056 |
| plain-w128 | 0 | 32,000 | 0.004 | 1,684,992 | 1.0838 |  | 837 |
| plain-w128 | 1 | 32,000 | 0.004 | 1,684,992 | 1.0780 |  | 854 |
| plain-w128 | 2 | 32,000 | 0.004 | 1,684,992 | 1.0719 |  | 815 |
| plain-w128 | 0 | 32,000 | 0.008 | 1,684,992 | 1.0862 |  | 1090 |
| plain-w160 | 0 | 32,000 | 0.001 | 2,597,696 | 1.0679 |  | 1528 |
| plain-w160 | 0 | 32,000 | 0.002 | 2,597,696 | 1.0484 |  | 1298 |
| plain-w160 | 0 | 32,000 | 0.004 | 2,597,696 | 1.0399 |  | 1315 |
| plain-w160 | 1 | 32,000 | 0.004 | 2,597,696 | 1.0432 |  | 1145 |
| plain-w160 | 2 | 32,000 | 0.004 | 2,597,696 | 1.0409 |  | 1729 |
| plain-w160 | 0 | 32,000 | 0.008 | 2,597,696 | 1.0499 |  | 1303 |
| plain-w184-modern | 0 | 32,000 | 0.0005 | 3,360,024 | 1.0167 |  | 3504 |
| plain-w184-modern | 0 | 32,000 | 0.001 | 3,360,024 | 1.0104 |  | 3496 |
| plain-w184-modern | 1 | 32,000 | 0.001 | 3,360,024 | 1.0141 |  | 3534 |
| plain-w184-modern | 2 | 32,000 | 0.001 | 3,360,024 | 1.0155 |  | 3618 |
| plain-w184-modern | 0 | 32,000 | 0.002 | 3,360,024 | 1.0107 |  | 3598 |
| plain-w192 | 0 | 32,000 | 0.001 | 3,707,008 | 1.0406 |  | 1282 |
| plain-w192 | 0 | 32,000 | 0.002 | 3,707,008 | 1.0125 |  | 1431 |
| plain-w192 | 1 | 32,000 | 0.002 | 3,707,008 | 1.0152 |  | 1223 |
| plain-w192 | 2 | 32,000 | 0.002 | 3,707,008 | 1.0138 |  | 1679 |
| plain-w192 | 0 | 32,000 | 0.004 | 3,707,008 | 1.0145 |  | 1326 |
| plain-w224 | 0 | 32,000 | 0.001 | 5,012,928 | 1.0124 |  | 1440 |
| plain-w224 | 0 | 32,000 | 0.002 | 5,012,928 | 0.9946 |  | 1415 |
| plain-w224 | 1 | 32,000 | 0.002 | 5,012,928 | 1.0021 |  | 1458 |
| plain-w224 | 2 | 32,000 | 0.002 | 5,012,928 | 0.9973 |  | 1431 |
| plain-w224 | 0 | 32,000 | 0.004 | 5,012,928 | 0.9991 |  | 1414 |
| plain-w224-modern | 0 | 32,000 | 0.00025 | 4,952,368 | 1.0030 | 1.0004 | 3337 |
| plain-w224-modern | 0 | 32,000 | 0.0005 | 4,952,368 | 0.9937 | 0.9935 | 3788 |
| plain-w224-modern | 1 | 32,000 | 0.0005 | 4,952,368 | 0.9950 | 0.9943 | 3478 |
| plain-w224-modern | 2 | 32,000 | 0.0005 | 4,952,368 | 0.9952 | 0.9920 | 5833 |
| plain-w224-modern | 0 | 32,000 | 0.001 | 4,952,368 | 0.9967 | 0.9916 | 3616 |
| plain-w224-modern | 0 | 32,000 | 0.002 | 4,952,368 | 1.0004 | 0.9948 | 5274 |
| plain-w96 | 0 | 32,000 | 0.001 | 968,896 | 1.1649 |  | 919 |
| plain-w96 | 0 | 32,000 | 0.002 | 968,896 | 1.1602 |  | 767 |
| plain-w96 | 1 | 32,000 | 0.002 | 968,896 | 1.1587 |  | 771 |
| plain-w96 | 2 | 32,000 | 0.002 | 968,896 | 1.1606 |  | 688 |
| attn-c1 | 0 | 8,000 | 0.0005 | 4,673,280 | 1.1498 | 1.1413 | 480 |
| attn-c1 | 0 | 8,000 | 0.001 | 4,673,280 | 1.1167 | 1.1066 | 555 |
| attn-c1 | 0 | 8,000 | 0.002 | 4,673,280 | 1.0682 | 1.0558 | 533 |
| attn-c1-modern | 0 | 8,000 | 0.0005 | 4,602,016 | 1.0858 | 1.0843 | 1367 |
| attn-c1-modern | 0 | 8,000 | 0.001 | 4,602,016 | 1.0784 | 1.0739 | 1190 |
| attn-c1-modern | 0 | 8,000 | 0.002 | 4,602,016 | 1.0640 | 1.0568 | 1032 |
| attn-c2 | 0 | 8,000 | 0.0005 | 4,936,448 | 1.1314 | 1.1229 | 558 |
| attn-c2 | 0 | 8,000 | 0.001 | 4,936,448 | 1.0833 | 1.0730 | 551 |
| attn-c2 | 0 | 8,000 | 0.002 | 4,936,448 | 1.0600 | 1.0480 | 544 |
| attn-c2-modern | 0 | 8,000 | 0.0005 | 4,865,184 | 1.0595 | 1.0521 | 1364 |
| attn-c2-modern | 0 | 8,000 | 0.001 | 4,865,184 | 1.0447 | 1.0380 | 884 |
| attn-c2-modern | 0 | 8,000 | 0.002 | 4,865,184 | 1.0449 | 1.0357 | 833 |
| attn-c3-l12-modern | 0 | 8,000 | 0.0005 | 7,231,984 | 1.0356 | 1.0278 | 1482 |
| attn-c3-l12-modern | 0 | 8,000 | 0.001 | 7,231,984 | 1.0239 | 1.0162 | 1674 |
| attn-c3-l12-modern | 0 | 8,000 | 0.002 | 7,231,984 | 1.0223 | 1.0128 | 1674 |
| attn-l16-modern | 0 | 8,000 | 0.0005 | 9,598,784 | 1.0199 | 1.0144 | 2116 |
| attn-l16-modern | 0 | 8,000 | 0.001 | 9,598,784 | 1.0066 | 0.9998 | 1832 |
| attn-l16-modern | 1 | 8,000 | 0.001 | 9,598,784 | 1.0077 | 0.9990 | 2167 |
| attn-l16-modern | 2 | 8,000 | 0.001 | 9,598,784 | 1.0063 | 0.9996 | 2272 |
| attn-l16-modern | 0 | 8,000 | 0.002 | 9,598,784 | 1.0094 | 1.0024 | 1810 |
| attn | 0 | 8,000 | 0.0005 | 5,462,784 | 1.1155 | 1.1041 | 428 |
| attn | 0 | 8,000 | 0.001 | 5,462,784 | 1.0831 | 1.0723 | 436 |
| attn | 0 | 8,000 | 0.002 | 5,462,784 | 1.0575 | 1.0461 | 486 |
| attn-routed | 0 | 8,000 | 0.0005 | 5,480,004 | 1.1429 |  | 910 |
| attn-routed | 0 | 8,000 | 0.001 | 5,480,004 | 1.1166 |  | 1050 |
| attn-routed | 1 | 8,000 | 0.001 | 5,480,004 | 1.1119 |  | 1011 |
| attn-routed | 2 | 8,000 | 0.001 | 5,480,004 | 1.1152 |  | 919 |
| attn-routed | 0 | 8,000 | 0.002 | 5,480,004 | 1.0961 |  | 912 |
| both-c1 | 0 | 8,000 | 0.0005 | 994,304 | 1.2404 |  | 469 |
| both-c1 | 0 | 8,000 | 0.001 | 994,304 | 1.2107 |  | 416 |
| both-c1 | 1 | 8,000 | 0.001 | 994,304 | 1.1996 |  | 407 |
| both-c1 | 2 | 8,000 | 0.001 | 994,304 | 1.2059 |  | 410 |
| both-c1 | 0 | 8,000 | 0.002 | 994,304 | 1.1797 |  | 457 |
| both-c1-r24 | 0 | 8,000 | 0.0005 | 1,780,736 | 1.1961 |  | 1342 |
| both-c1-r24 | 0 | 8,000 | 0.001 | 1,780,736 | 1.1654 |  | 818 |
| both-c1-r24 | 0 | 8,000 | 0.002 | 1,780,736 | 1.1324 |  | 1269 |
| both-c12-l16-modern | 0 | 8,000 | 0.0005 | 9,602,544 | 1.0285 | 1.0205 | 2350 |
| both-c12-l16-modern | 0 | 8,000 | 0.001 | 9,602,544 | 1.0207 | 1.0133 | 2700 |
| both-c12-l16-modern | 1 | 8,000 | 0.001 | 9,602,544 | 1.0225 | 1.0139 | 2453 |
| both-c12-l16-modern | 2 | 8,000 | 0.001 | 9,602,544 | 1.0211 | 1.0134 | 2389 |
| both-c12-l16-modern | 0 | 8,000 | 0.002 | 9,602,544 | 1.0193 | 1.0103 | 2388 |
| both-c2 | 0 | 8,000 | 0.0005 | 1,783,040 | 1.1882 |  | 429 |
| both-c2 | 0 | 8,000 | 0.001 | 1,783,040 | 1.1313 |  | 430 |
| both-c2 | 1 | 8,000 | 0.001 | 1,783,040 | 1.1379 |  | 418 |
| both-c2 | 2 | 8,000 | 0.001 | 1,783,040 | 1.1459 |  | 421 |
| both-c2 | 0 | 8,000 | 0.002 | 1,783,040 | 1.1195 |  | 436 |
| both-c6-modern | 0 | 8,000 | 0.0005 | 4,867,064 | 1.0851 | 1.0804 | 904 |
| both-c6-modern | 0 | 8,000 | 0.001 | 4,867,064 | 1.0624 | 1.0548 | 1109 |
| both-c6-modern | 0 | 8,000 | 0.002 | 4,867,064 | 1.0549 | 1.0459 | 1242 |
| both-c8 | 0 | 8,000 | 0.001 | 6,515,456 | 1.0788 |  | 533 |
| both-c8 | 1 | 8,000 | 0.001 | 6,515,456 | 1.0743 |  | 550 |
| both-c8 | 2 | 8,000 | 0.001 | 6,515,456 | 1.0773 |  | 489 |
| both-c9-l12-modern | 0 | 8,000 | 0.0005 | 7,234,804 | 1.0564 | 1.0499 | 2040 |
| both-c9-l12-modern | 0 | 8,000 | 0.001 | 7,234,804 | 1.0404 | 1.0328 | 1721 |
| both-c9-l12-modern | 0 | 8,000 | 0.002 | 7,234,804 | 1.0307 | 1.0205 | 1954 |
| both-fitted | 0 | 8,000 | 0.0005 | 3,360,512 | 1.1573 | 1.1407 | 441 |
| both-fitted | 0 | 8,000 | 0.001 | 3,360,512 | 1.1227 | 1.1067 | 725 |
| both-fitted | 0 | 8,000 | 0.002 | 3,360,512 | 1.1004 | 1.0849 | 662 |
| both-freed | 0 | 8,000 | 0.0005 | 3,394,952 | 1.1943 |  | 1216 |
| both-freed | 0 | 8,000 | 0.001 | 3,394,952 | 1.1220 |  | 1270 |
| both-freed | 0 | 8,000 | 0.002 | 3,394,952 | 1.1000 |  | 1228 |
| both-frozen-picks | 0 | 8,000 | 0.0005 | 3,394,952 | 1.2182 |  | 753 |
| both-frozen-picks | 0 | 8,000 | 0.001 | 3,394,952 | 1.1690 |  | 760 |
| both-frozen-picks | 0 | 8,000 | 0.002 | 3,394,952 | 1.1475 |  | 749 |
| both-held | 0 | 8,000 | 0.0005 | 3,394,952 | 1.1893 |  | 1574 |
| both-held | 0 | 8,000 | 0.001 | 3,394,952 | 1.1325 |  | 1526 |
| both-held | 0 | 8,000 | 0.002 | 3,394,952 | 1.1247 |  | 1545 |
| both-kept | 0 | 8,000 | 0.0005 | 3,394,952 | 1.2194 |  | 1572 |
| both-kept | 0 | 8,000 | 0.001 | 3,394,952 | 1.1837 |  | 1686 |
| both-kept | 0 | 8,000 | 0.002 | 3,394,952 | 1.1482 |  | 1610 |
| both-l16-modern | 0 | 8,000 | 0.0005 | 3,294,032 | 1.0668 |  | 1903 |
| both-l16-modern | 0 | 8,000 | 0.001 | 3,294,032 | 1.0508 |  | 1866 |
| both-l16-modern | 0 | 8,000 | 0.002 | 3,294,032 | 1.0466 |  | 1771 |
| both | 0 | 8,000 | 0.0005 | 3,360,512 | 1.1466 |  | 446 |
| both | 0 | 8,000 | 0.001 | 3,360,512 | 1.0976 |  | 494 |
| both | 1 | 8,000 | 0.001 | 3,360,512 | 1.0975 |  | 501 |
| both | 2 | 8,000 | 0.001 | 3,360,512 | 1.1061 |  | 504 |
| both | 0 | 8,000 | 0.002 | 3,360,512 | 1.0802 |  | 662 |
| both-modern | 0 | 8,000 | 0.0005 | 3,289,936 | 1.0982 |  | 890 |
| both-modern | 0 | 8,000 | 0.001 | 3,289,936 | 1.0681 |  | 866 |
| both-modern | 0 | 8,000 | 0.002 | 3,289,936 | 1.0626 |  | 877 |
| both-routed-argmax | 0 | 8,000 | 0.0005 | 3,394,952 | 1.2087 |  | 1622 |
| both-routed-argmax | 0 | 8,000 | 0.001 | 3,394,952 | 1.1594 |  | 1440 |
| both-routed-argmax | 1 | 8,000 | 0.001 | 3,394,952 | 1.1553 |  | 1446 |
| both-routed-argmax | 2 | 8,000 | 0.001 | 3,394,952 | 1.1596 |  | 1442 |
| both-routed-argmax | 0 | 8,000 | 0.002 | 3,394,952 | 1.1360 |  | 1526 |
| both-routed-keys | 0 | 8,000 | 0.0005 | 3,398,016 | 1.1991 |  | 1545 |
| both-routed-keys | 0 | 8,000 | 0.001 | 3,398,016 | 1.1602 |  | 1438 |
| both-routed-keys | 1 | 8,000 | 0.001 | 3,398,016 | 1.1429 |  | 1439 |
| both-routed-keys | 2 | 8,000 | 0.001 | 3,398,016 | 1.1488 |  | 1448 |
| both-routed-keys | 0 | 8,000 | 0.002 | 3,398,016 | 1.1253 |  | 1492 |
| both-routed | 0 | 8,000 | 0.0005 | 3,394,952 | 1.1906 |  | 1450 |
| both-routed | 0 | 8,000 | 0.001 | 3,394,952 | 1.1455 |  | 1602 |
| both-routed | 1 | 8,000 | 0.001 | 3,394,952 | 1.1492 |  | 1586 |
| both-routed | 2 | 8,000 | 0.001 | 3,394,952 | 1.1409 |  | 1454 |
| both-routed | 0 | 8,000 | 0.002 | 3,394,952 | 1.1208 |  | 1468 |
| both-stopped-router | 0 | 8,000 | 0.0005 | 3,394,952 | 1.1865 |  | 1560 |
| both-stopped-router | 0 | 8,000 | 0.001 | 3,394,952 | 1.1440 |  | 1550 |
| both-stopped-router | 0 | 8,000 | 0.002 | 3,394,952 | 1.1271 |  | 1682 |
| ff | 0 | 8,000 | 0.0005 | 4,413,184 | 1.1287 | 1.1165 | 397 |
| ff | 0 | 8,000 | 0.001 | 4,413,184 | 1.0884 | 1.0762 | 836 |
| ff | 0 | 8,000 | 0.002 | 4,413,184 | 1.0734 | 1.0602 | 790 |
| ff-routed | 0 | 8,000 | 0.0005 | 4,430,404 | 1.1460 |  | 962 |
| ff-routed | 0 | 8,000 | 0.001 | 4,430,404 | 1.1011 |  | 2010 |
| ff-routed | 1 | 8,000 | 0.001 | 4,430,404 | 1.0998 |  | 964 |
| ff-routed | 2 | 8,000 | 0.001 | 4,430,404 | 1.0923 |  | 923 |
| ff-routed | 0 | 8,000 | 0.002 | 4,430,404 | 1.0884 |  | 916 |
| full | 0 | 8,000 | 0.0005 | 6,515,456 | 1.1072 |  | 380 |
| full | 0 | 8,000 | 0.001 | 6,515,456 | 1.0784 |  | 492 |
| full | 1 | 8,000 | 0.001 | 6,515,456 | 1.0744 |  | 409 |
| full | 2 | 8,000 | 0.001 | 6,515,456 | 1.0772 |  | 426 |
| full | 0 | 8,000 | 0.002 | 6,515,456 | 1.0538 |  | 397 |
| l16-modern | 0 | 8,000 | 0.0005 | 12,756,800 | 1.0280 | 1.0240 | 1750 |
| l16-modern | 0 | 8,000 | 0.001 | 12,756,800 | 1.0199 | 1.0120 | 1848 |
| l16-modern | 0 | 8,000 | 0.002 | 12,756,800 | 1.0226 | 1.0151 | 1795 |
| modern | 0 | 8,000 | 0.0005 | 6,444,192 | 1.0610 |  | 845 |
| modern | 0 | 8,000 | 0.001 | 6,444,192 | 1.0575 |  | 801 |
| modern | 0 | 8,000 | 0.002 | 6,444,192 | 1.0591 |  | 785 |
| plain-l1 | 0 | 8,000 | 0.0005 | 987,136 | 1.4541 |  | 63 |
| plain-l1 | 0 | 8,000 | 0.001 | 987,136 | 1.4254 |  | 78 |
| plain-l1 | 1 | 8,000 | 0.001 | 987,136 | 1.4285 |  | 72 |
| plain-l1 | 2 | 8,000 | 0.001 | 987,136 | 1.4257 |  | 63 |
| plain-l1 | 0 | 8,000 | 0.002 | 987,136 | 1.4204 |  | 293 |
| plain-l2 | 0 | 8,000 | 0.0005 | 1,776,896 | 1.2171 |  | 648 |
| plain-l2 | 0 | 8,000 | 0.001 | 1,776,896 | 1.1750 |  | 117 |
| plain-l2 | 1 | 8,000 | 0.001 | 1,776,896 | 1.1799 |  | 114 |
| plain-l2 | 2 | 8,000 | 0.001 | 1,776,896 | 1.1775 |  | 108 |
| plain-l2 | 0 | 8,000 | 0.002 | 1,776,896 | 1.1659 |  | 121 |
| plain-l4 | 0 | 8,000 | 0.0005 | 3,356,416 | 1.1657 |  | 199 |
| plain-l4 | 0 | 8,000 | 0.001 | 3,356,416 | 1.1113 |  | 260 |
| plain-l4 | 1 | 8,000 | 0.001 | 3,356,416 | 1.1146 |  | 218 |
| plain-l4 | 2 | 8,000 | 0.001 | 3,356,416 | 1.1214 |  | 208 |
| plain-l4 | 0 | 8,000 | 0.002 | 3,356,416 | 1.0984 |  | 199 |
| plain-l4-modern | 0 | 8,000 | 0.0005 | 3,287,888 | 1.1524 |  | 451 |
| plain-l4-modern | 0 | 8,000 | 0.001 | 3,287,888 | 1.1173 |  | 429 |
| plain-l4-modern | 0 | 8,000 | 0.002 | 3,287,888 | 1.1128 |  | 404 |
| plain-l6 | 0 | 8,000 | 0.0005 | 4,935,936 | 1.1317 |  | 291 |
| plain-l6 | 0 | 8,000 | 0.001 | 4,935,936 | 1.1021 |  | 565 |
| plain-l6 | 1 | 8,000 | 0.001 | 4,935,936 | 1.0864 |  | 304 |
| plain-l6 | 2 | 8,000 | 0.001 | 4,935,936 | 1.0971 |  | 304 |
| plain-l6 | 0 | 8,000 | 0.002 | 4,935,936 | 1.0743 |  | 291 |
| plain-w128 | 0 | 8,000 | 0.0005 | 1,684,992 | 1.2433 |  | 198 |
| plain-w128 | 0 | 8,000 | 0.001 | 1,684,992 | 1.1949 |  | 261 |
| plain-w128 | 1 | 8,000 | 0.001 | 1,684,992 | 1.1867 |  | 207 |
| plain-w128 | 2 | 8,000 | 0.001 | 1,684,992 | 1.2000 |  | 243 |
| plain-w128 | 0 | 8,000 | 0.002 | 1,684,992 | 1.1674 |  | 198 |
| plain-w160 | 0 | 8,000 | 0.0005 | 2,597,696 | 1.1878 |  | 272 |
| plain-w160 | 0 | 8,000 | 0.001 | 2,597,696 | 1.1503 |  | 342 |
| plain-w160 | 1 | 8,000 | 0.001 | 2,597,696 | 1.1540 |  | 282 |
| plain-w160 | 2 | 8,000 | 0.001 | 2,597,696 | 1.1589 |  | 310 |
| plain-w160 | 0 | 8,000 | 0.002 | 2,597,696 | 1.1185 |  | 272 |
| plain-w184-modern | 0 | 8,000 | 0.0005 | 3,360,024 | 1.1035 |  | 871 |
| plain-w184-modern | 0 | 8,000 | 0.001 | 3,360,024 | 1.0828 |  | 873 |
| plain-w184-modern | 0 | 8,000 | 0.002 | 3,360,024 | 1.0820 |  | 872 |
| plain-w192 | 0 | 8,000 | 0.0005 | 3,707,008 | 1.1527 |  | 303 |
| plain-w192 | 0 | 8,000 | 0.001 | 3,707,008 | 1.1194 |  | 443 |
| plain-w192 | 1 | 8,000 | 0.001 | 3,707,008 | 1.1191 |  | 321 |
| plain-w192 | 2 | 8,000 | 0.001 | 3,707,008 | 1.1146 |  | 348 |
| plain-w192 | 0 | 8,000 | 0.002 | 3,707,008 | 1.0837 |  | 304 |
| plain-w224 | 0 | 8,000 | 0.0005 | 5,012,928 | 1.1208 |  | 353 |
| plain-w224 | 0 | 8,000 | 0.001 | 5,012,928 | 1.0915 |  | 479 |
| plain-w224 | 1 | 8,000 | 0.001 | 5,012,928 | 1.0979 |  | 373 |
| plain-w224 | 2 | 8,000 | 0.001 | 5,012,928 | 1.1027 |  | 373 |
| plain-w224 | 0 | 8,000 | 0.002 | 5,012,928 | 1.0648 |  | 353 |
| plain-w224-modern | 0 | 8,000 | 0.0005 | 4,952,368 | 1.0714 | 1.0623 | 1021 |
| plain-w224-modern | 0 | 8,000 | 0.001 | 4,952,368 | 1.0715 | 1.0640 | 887 |
| plain-w224-modern | 0 | 8,000 | 0.002 | 4,952,368 | 1.0684 | 1.0604 | 933 |
| plain-w96 | 0 | 8,000 | 0.0005 | 968,896 | 1.3421 |  | 185 |
| plain-w96 | 0 | 8,000 | 0.001 | 968,896 | 1.2638 |  | 182 |
| plain-w96 | 1 | 8,000 | 0.001 | 968,896 | 1.2569 |  | 181 |
| plain-w96 | 2 | 8,000 | 0.001 | 968,896 | 1.2640 |  | 179 |
| plain-w96 | 0 | 8,000 | 0.002 | 968,896 | 1.2306 |  | 201 |

## Reproducing

`nix-shell` gives the environment. One command reproduces any run in the table above:

```sh
python -m weightbank.train <configuration> --seed <seed> --steps <steps> --rate <learning rate>
```

It writes `runs/<steps>/<configuration>-lr<learning rate>-s<seed>.json`.
A configuration's name is its cell's name in the ledger. `python -m weightbank.loop
--gpu-hours <hours>` runs one round, and `python -m weightbank.report`
rebuilds this file and the chart.
