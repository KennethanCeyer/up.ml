# Visualization, `up.num` Interop, and Live `for`-Loop Progress Bars

During multi-epoch training loops, `src/viz.up` lets you render smooth in-place terminal progress animations, inspect ASCII loss curves and confusion matrices without leaving the terminal, export publication-ready SVG/CSV curves, and exchange tensors zero-copy with `up.num` and `up.plot`.

## Live In-Place `for`-Loop Progress Bar Animation (`ProgressBar`)

Wrap any `for step in range(totalSteps)` training loop with `ProgressBar(totalSteps, width, title)`. Calling `pb.update(step + 1, lossVal, metricsText)` overwrites the current terminal line in place using ANSI `\r\x1b[K` + `io.flush()`, animating the spinner, progress bar, percentage, iterations/sec, ETA, and an inline Unicode sparkline (`██▇▆▄▃▂▁`) of recent losses:

```up
import { AdamWOptimizer, AutogradEngine, LinearLayer, ProgressBar, asciiLineChart, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 42)
    fc = LinearLayer(eng, 2, 1)
    opt = AdamWOptimizer(fc.params(), 0.08, 0.9, 0.999, 1e-8, 0.0)
    xs = eng.makeTensor([4, 2], [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], false)
    ys = eng.makeTensor([4, 1], [0.0, 1.0, 1.0, 2.0], false)

    steps = 20
    pb = ProgressBar(steps, 20, "train", false)
    losses = List<float>()
    for step in range(steps) {
        eng.clearTape()
        opt.zeroGrad()
        loss = eng.mseLoss(fc.forward(eng, xs), ys)
        lVal = loss.item()
        losses.push(lVal)
        eng.backward(loss)
        opt.step()
        pb.update(step + 1, lVal, "loss=" + formatFloat(lVal, 4))
    }
    pb.finish("final_loss=" + formatFloat(losses[steps - 1], 4))
    print(asciiLineChart(losses, 36, 6, "MSE Loss"))
}
```

## Interoperating with `up.num` and `up.plot`

- **Zero-copy `NdArrayView` bridge**: Convert any `Tensor` to a strided `up.num`-compatible view with `tensorToNdArrayView(tensor)` and back into `AutogradEngine` with `ndArrayViewToTensor(eng, view, requiresGrad)`.
- **Exporting curves & tabular telemetry**:
  - `sparkline(values)`: compact inline trend bar (`▁▂▃▄▅▆▇█`)
  - `asciiLineChart(values, width, height, title)`: terminal line plot with Y-axis bounds
  - `confusionMatrixAscii(yTrue, yPred, numClasses)`: terminal confusion matrix table
  - `exportLossCurveSvg(trainVals, valVals, title, subtitle, dark)`: dual-series SVG chart (dark & light)
  - `exportMetricsCsv(path, headers, rows)`: standard CSV export for `up.num` statistical analysis or `up.plot` charts

```up
import { AutogradEngine, deviceCpu, ndArrayViewToTensor, sparkline, tensorToNdArrayView } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 7)
    w = eng.randnTensor([4, 8], 0.2, true)
    view = tensorToNdArrayView(w)
    w2 = ndArrayViewToTensor(eng, view, false)
    print("shape=" + str(view.shape[0]) + "x" + str(view.shape[1]) + " contiguous=" + str(view.isContiguous()) + " numel=" + str(w2.numel()))
    print("spark=" + sparkline([0.9, 0.6, 0.4, 0.2, 0.08]))
}
```

See the full animated `termrec` recording and generated charts in [`examples/08_training_viz_and_progress/`](../../examples/08_training_viz_and_progress/).
