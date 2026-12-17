# 02: Conv2d, LSTM, GRU & Transformer Forward

Runs forward inference across a 2D image classifier (SimpleCnn), sequence encoders (LSTM, GRU), and a pre-norm TransformerBlock.

## Core Code

```up
import { AutogradEngine, GruLayer, LstmLayer, SimpleCnn, Tensor, TransformerBlock, deviceCpu } from up.ml

func main() {
    eng = AutogradEngine(deviceCpu(), 11)
    cnn = SimpleCnn(eng, 1, 6, 6, 2)
    cnnOut = cnn.forward(eng, eng.randnTensor([1, 6, 6], 0.5, false))

    lstm = LstmLayer(eng, 8, 8)
    gru = GruLayer(eng, 8, 8)
    seq = List<Tensor>()
    for t in range(4) { seq.push(eng.randnTensor([1, 8], 0.4, false)) }
    lstmOut = lstm.forwardSeq(eng, seq)
    gruOut = gru.forwardSeq(eng, seq)

    tb = TransformerBlock(eng, 16, 32)
    tbOut = tb.forward(eng, eng.randnTensor([4, 16], 0.3, false))
    print("cnn_logits=[" + formatFloat(cnnOut.data[0], 4) + ", " + formatFloat(cnnOut.data[1], 4) + "] lstm0=" + formatFloat(lstmOut.data[0], 4) + " gru0=" + formatFloat(gruOut.data[0], 4) + " tb0=" + formatFloat(tbOut.data[0], 4))
}
```

## Run

```bash
up run -O3 examples/02_cnn_and_rnn/main.up
```

## Terminal Recording (`termrec`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./termrec_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./termrec_light.svg">
  <img src="./termrec_dark.svg" width="680" alt="Conv2d, LSTM, GRU & Transformer Forward terminal recording">
</picture>

## Execution & Inference Output

SimpleCnn([1,6,6]) outputs logits [-0.3575, 0.8714] -> pred_class=1; LSTM, GRU, and Transformer emit hidden states.

```text
cnn_infer   in=[1,6,6] -> logits=[-0.3575, 0.8714] pred_class=1 energy=0.4435
lstm_infer  in=[4,8]   -> h_last[0..2]=[0.2103, -0.0435, -0.0084] energy=0.0091
gru_infer   in=[4,8]   -> h_last[0..2]=[0.0732, 0.3207, 0.0487] energy=0.0217
xform_infer in=[4,16]  -> tok0[0..2]=[0.8882, 1.2195, 1.4380] energy=0.9926
```

## Chart (`up.plot`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./arch_metrics_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./arch_metrics_light.svg">
  <img src="./arch_metrics_dark.svg" width="640" alt="Conv2d, LSTM, GRU & Transformer Forward up.plot chart">
</picture>

Full source: [`main.up`](./main.up) | Raw output: [`output.txt`](./output.txt)
