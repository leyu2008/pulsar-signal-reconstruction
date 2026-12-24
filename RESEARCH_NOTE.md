# What happens when half a pulsar signal goes missing?

**Leyu Tang**

The [PTD II](https://arxiv.org/abs/2508.14403) project I co-authored kept the raw data around detected pulses. That made it possible to follow a single event from the original time–frequency data to a one-dimensional signal. For this follow-up, I wanted to see what would happen if I hid a chunk of that signal and asked a small model to fill it in.

![Six example pulse profiles from PTD II after dedispersion](results/pilot/overview.png)

*Six example pulses. Each curve combines frequency channels after correcting for the delay between them. The vertical scale is uncalibrated.*

I wanted the experiment to fit on my Mac M3, so I kept the models small and used linear interpolation as a starting point. The networks learned corrections to the interpolated curve. I tried two kinds of gaps: individual points scattered across the signal, and one continuous stretch. Each test pulsar was held out of training for that run.

The two examples below are the result I find easiest to explain. In both, the gray region covers half the signal and hides its highest point.

![Two hidden-peak examples showing the recorded signal, linear interpolation, and the MLP reconstruction](results/extension/peak_examples.png)

*Top: the MLP makes the gap reconstruction slightly worse. Bottom: it follows the broader shape better than linear interpolation, cutting the gap RMSE from 0.094 to 0.050. In that bottom example, both methods still miss the peak height by the same amount.*

That distinction was the most useful takeaway for me. If I only looked at the average error in the gap, I could come away thinking the pulse peak had been recovered. Looking at the curves shows how the reconstruction can improve across most of the gap while missing a short, sharp peak.

After expanding the dataset to **9,887 profiles**, the MLP's average gap error was **15.8% lower than linear interpolation** for half-length gaps on the original test group. With scattered missing points, the CNN had the lowest average error at all three tested rates. I would choose which model to try based on how samples are missing.

I chose the question and set the local compute budget. ChatGPT/Codex helped with the code, experiments, analysis, and writing.

[Project and reproduction instructions](README.md) · [Peak examples and results](results/extension/REPORT.md) · [Results after expanding the dataset](results/expanded/REPORT.md)
