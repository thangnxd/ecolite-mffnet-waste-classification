"""CPU benchmark with frozen ImageNet features and cached global averages."""
from pathlib import Path
import json
import time
import torch
import argparse
from torch import nn
from torchvision import datasets, transforms as T
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from ressemo import ResSeMoAdapted

root = Path(__file__).resolve().parents[1]
out = root / 'models/local_cpu'
torch.set_num_threads(4)
torch.manual_seed(42)
data = datasets.ImageFolder(root / 'data/trashnet/dataset-resized', T.Compose([
    T.Resize((224, 224)), T.ToTensor(),
    T.Normalize([.485,.456,.406], [.229,.224,.225])]))
assert len(data) == 2527
model = ResSeMoAdapted().eval().to(memory_format=torch.channels_last)
model.backbone.requires_grad_(False)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reuse', action='store_true', help='Use cached features only if data and weights are unchanged')
cache = out / 'ressemo_features.pth'


def extract():
    features = []
    with torch.no_grad():
        for i, (x, _) in enumerate(DataLoader(data, batch_size=16)):
            a, b = [branch(x.contiguous(memory_format=torch.channels_last)) for branch in model.backbone]
            # GAP commutes with channel scaling and linear 1x1 fusion.
            pair = model.pool(a), model.pool(b)
            if i == 0:
                torch.testing.assert_close(model.classify(a,b), model.classify(*pair), atol=1e-5, rtol=1e-4)
            features.append(torch.cat(pair, 1))
            if i % 20 == 0:
                print(i, len(data), flush=True)
    z = torch.cat(features)
    torch.save(z, cache)
    return z


def latency(net, x):
    for _ in range(5):
        net(x)
    start = time.perf_counter()
    for _ in range(30):
        net(x)
    return round((time.perf_counter()-start)*1000/30, 2)


@torch.inference_mode()
def evaluate_edge(test, y):
    edge = torch.jit.load(str(root/'models/colab_gpu/Proposed_EcoLite_MFFNet_Edge.pt'),
                          map_location='cpu').eval()
    preds = []
    for batch, _ in DataLoader(torch.utils.data.Subset(data, test), batch_size=16):
        preds.append(edge(batch.contiguous(memory_format=torch.channels_last)).argmax(1))
    pred = torch.cat(preds)
    return dict(model='EcoLite TorchScript', test_correct=int((pred == y[test]).sum()),
                report=classification_report(y[test], pred, target_names=data.classes,
                                             output_dict=True, zero_division=0),
                confusion_matrix=confusion_matrix(y[test], pred).tolist(),
                cpu_ms_4_threads_channels_last=latency(edge, batch[:1].contiguous(memory_format=torch.channels_last)))


def predict(z):
    return model.classify(*z.split([1024, 960], dim=1))


def benchmark(z):
    y = torch.tensor(data.targets)
    train, rest = train_test_split(list(range(len(y))), test_size=.30,
                                   random_state=42, stratify=data.targets)
    val, test = train_test_split(rest, test_size=.50, random_state=42, stratify=y[rest])
    assert [len(train), len(val), len(test)] == [1768, 379, 380]
    torch.manual_seed(42)
    batches = DataLoader(TensorDataset(z[train], y[train]), 32, shuffle=True)
    loss_fn = nn.CrossEntropyLoss((len(train)/(6*y[train].bincount())).sqrt())
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=.001, weight_decay=.0001)
    path = out / 'ResSeMoAdapted_frozen.pth'
    best = -1
    history = []
    for epoch in range(1, 19):
        model.train()
        model.backbone.eval()
        for batch, labels in batches:
            opt.zero_grad()
            loss_fn(predict(batch), labels).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            correct = int((predict(z[val]).argmax(1) == y[val]).sum())
        history.append(correct)
        if correct > best:
            best, selected = correct, epoch
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True))
    with torch.inference_mode():
        pred = predict(z[test]).argmax(1)
        x = data[test[0]][0].unsqueeze(0).contiguous(memory_format=torch.channels_last)
        torch.testing.assert_close(model(x), predict(z[test[:1]]), atol=.001, rtol=.001)
        ms = latency(model, x)
    report = classification_report(y[test], pred, target_names=data.classes,
                                   output_dict=True, zero_division=0)
    result = dict(model='ResSeMoAdapted', protocol='frozen ImageNet, 18 head epochs',
                  seed=42, split=[len(train), len(val), len(test)], classes=data.classes,
                  params=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  size_MiB=round(path.stat().st_size/2**20, 2), best_epoch=selected,
                  val_correct=history, val_accuracy=best/len(val),
                  test_correct=int((pred == y[test]).sum()), report=report,
                  confusion_matrix=confusion_matrix(y[test], pred).tolist(),
                  cpu_ms_4_threads_channels_last=round(ms, 2), torch=torch.__version__)
    result['edge_reference'] = evaluate_edge(test, y)
    print(result)
    (out/'ressemo_frozen.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    args = parser.parse_args()
    benchmark(torch.load(cache, weights_only=True) if args.reuse else extract())
