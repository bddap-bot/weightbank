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

{{run-end}}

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

**At 128,000 steps we cannot say whether attention sharing beats either whole-layer
cycling or a narrower unshared model at equal storage once each has its own tuned
rate.** Round 34 tested twelve whole layers cycled through sixteen modules
(9,602,544 weights) on seed 0. Raising the rate from 0.001 to 0.002 lowered
validation loss from 0.9271 to 0.9223 and held-out loss from 0.9249 to 0.9187.
At 0.002 the four attention chunks from round 30 did better on validation
(0.92023) but worse held out (0.92017). Attention's rate came from 32,000 steps.
The remaining budget could cover neither the 0.004 run for cycling nor the
comparison on seeds 1 and 2. The narrower model's earlier comparison was at eight modules
and 32,000 steps. We have no corresponding sixteen-module result.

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
widen or undo the measurement is in the ledger as open hypotheses: the whole-chunk arm at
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

{{axes}}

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

{{hypotheses}}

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

{{rounds}}

### The modern cells beside the classic architecture

Each cell of the modern architecture that has three seeds at the long budget, beside the
same cell in the classic architecture where that cell has runs. A plain model narrowed in
width alone that has no classic twin is set beside the classic narrower plain curve read at
its stored weights, interpolated seed by seed as the gaps below are. One cell does not store
the same weights in both architectures: the modern one has no position table, its norms have
no bias, and its feed-forward hidden width is rounded down. Each cell is at its own chosen
learning rate.

{{beside-classic}}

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

{{memory}}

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

{{maps}}

{{map-spread}}

A movable map is the one map here that training can change. It starts as the mod map and
keeps a score for every module and chunk: {{map-lead}} for the module's mod-map chunk and nothing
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

{{moved-maps}}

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

{{cells}}

## The gaps at both budgets

Each plain curve is read at the configuration's stored weights by interpolating mean loss
linearly in the logarithm of stored weights, and the gap is taken to whichever curve is lower
there. Seeds share batches across configurations, so the gap is also computed seed by seed
(the configuration at seed s against that same curve drawn from the plain runs of seed s);
the range of those three is beside each mean. At the long budget seed 0 is also the seed the
learning rates were chosen on, so each seed-0 loss is the lowest of the rates tried; the
column without seed 0 is the gap over the two seeds that took no part in the choice.

{{both-budgets}}

Between the two budgets both the learning rate and the number of steps change. The next
table changes the rate alone: the first budget, seed 0 only, with every configuration at 1e-3
and then at the best of the three rates tried for it at that budget (the short sweep below),
both read against the plain curve the first-budget gap above uses. Each loss on the
right-hand side is the lowest of three, and a one-seed gap carries about a seed spread of
noise (0.002 to 0.009 in the per-configuration table); it can show a shift of the size of
the attention-routed and both-routed gaps and not one of the size of the feed-forward routed
gap.

{{rate-alone}}

The plain curves the gaps are read against, at both budgets:

{{plain}}

### Long budget, both plain curves

{{gaps-long}}

### First budget, both plain curves

{{gaps-first}}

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

{{short-sweep}}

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

{{long-sweep}}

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

{{sanity-first}}

Long budget, both at the full control's rate:

{{sanity-long}}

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

{{routers-long}}

First budget, every one at 1e-3:

{{routers-first}}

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
carries a bonus that starts at {{freed-lean}} and falls in a straight line to nothing by half of
training. At that bonus an untrained router leaves the map on {{freed-off-map}} of sampled picks,
so the handover does not jolt the model; the second half of training has no bonus, and the
model evaluated is the router alone. The quarter is the point the frozen and stopped
diagnostics above use.

`held` is a per-token pick from the first step with a constant bonus of {{held-lean}} on the score of
the module's mod-map chunk, kept at evaluation. An untrained router then puts {{held-on-map}} of a
module's picks on its mod-map chunk. The bonus is a standing lean, not a lock: a trained
router can outvote it token by token, and could learn to cancel it for a module outright,
so the table below is what says whether the assignment stayed the mod map's.

`kept` holds the assignment by force, with no handover. It is a per-token pick from the
first step whose bonus toward the module's mod-map chunk is set by a rule: it starts at
nothing and after every training step moves by {{kept-gain}} times how far the share of the
module's tokens whose top-scoring chunk is its mod-map chunk fell short of {{kept-share}}
(up) or was over it (down), never below nothing. The rule watches the top-scoring chunk,
the pick evaluation uses, and not the sampled one. A module whose router votes for the map
anyway ends with no bonus; one whose router votes away is pushed back toward {{kept-share}}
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

{{off-map}}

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
held pick's {{held-lean}}, and 24 of those 40 still ended under {{kept-share}} on the map on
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

{{fixed-map}}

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

{{sampled}}

## During training

Long budget: mean over seeds of validation loss on the first {{log-windows}} validation
windows, to show whether the ordering at the end of the budget was still moving.

{{during-training}}

## How much picks vary by input

Measured on the validation split with the picks inference makes. For each module, the share
of tokens whose pick is not that module's most common pick says how much the pick depends on
the input: 0 means the module always picks the same chunk, 0.75 is the most four chunks
allow. The table gives the mean of that share over modules and seeds, its lowest value in any
module of any seed, and the mean probability the router's softmax gives the chunk it picks
(0.25 is indifference, 1 is certainty), at both budgets.

{{pick-variation}}

The tables below are the long budget in full. The first column of numbers has one entry per
module, first module to last: the share of tokens off that module's most common pick. The
next has the router's mean probability for its pick. The usage columns pool all modules;
evenness is the entropy of usage divided by its maximum (1 is even).

### Feed-forward routed

{{picks:ff-routed}}

### Attention routed

{{picks:attn-routed}}

### Both routed

{{picks:both-routed}}

### Both routed, no sampling noise

{{picks:both-routed-argmax}}

### Both routed, key per chunk

{{picks:both-routed-keys}}

## Per configuration

Long budget:

{{summary-long}}

First budget:

{{summary-first}}

## Every run

Both experiments and the learning-rate sweep, from the run files.

{{runs}}

## Reproducing

`nix-shell` gives the environment. One command reproduces any run in the table above:

```sh
python -m weightbank.train <configuration> --seed <seed> --steps <steps> --rate <learning rate>
```

It writes `runs/<steps>/<configuration>-lr<learning rate>-s<seed>.json`.
A configuration's name is its cell's name in the ledger. `python -m weightbank.loop
--gpu-hours <hours>` runs one round, and `python -m weightbank.report`
rebuilds this file and the chart.
