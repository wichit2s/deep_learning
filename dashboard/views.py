from django.shortcuts import render
from django.http import StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
import torch
import json
from time import sleep

# Create your views here.
def home(request):
    return render(request, 'dashboard/home.html')

def training(request):
    return render(request, 'dashboard/training.html')

@csrf_exempt
def train(request):
    # Parse initial data from POST (frontend generated points as initial data)
    X = None
    y = None
    if request.method == 'POST':
        try:
            data = json.loads(request.body.decode() or '{}')
            pts = data.get('pts') or data.get('points') or data.get('X')
            if pts and isinstance(pts, list) and len(pts) > 0:
                # pts: list of {x,y,l} or [x,y] or [x,y,l]
                if isinstance(pts[0], dict):
                    X_list = [[float(p['x']), float(p['y'])] for p in pts]
                    # l may be 'l' or 'label'
                    y_list = [[float(p.get('l', p.get('label', 0)))] for p in pts]
                elif isinstance(pts[0], (list, tuple)):
                    # [x,y] or [x,y,l]
                    if len(pts[0]) >= 3:
                        X_list = [[float(p[0]), float(p[1])] for p in pts]
                        y_list = [[float(p[2])] for p in pts]
                    else:
                        X_list = [[float(p[0]), float(p[1])] for p in pts]
                        y_list = [[1.0 if float(p[0])*1.5+float(p[1])-0.5 > 0 else 0.0] for p in pts]
                else:
                    X_list = None
                    y_list = None
                if X_list is not None:
                    X = torch.tensor(X_list, dtype=torch.float32)
                    y = torch.tensor(y_list, dtype=torch.float32)
        except Exception:
            # fallback to default synthetic data below
            X = None
            y = None

    def generate():
        nonlocal X, y
        if X is None or y is None:
            torch.manual_seed(42)
            X_local = torch.randn(200, 2)
            y_local = ((X_local[:,0]*1.5+X_local[:,1]-0.5)>0).float().unsqueeze(1)
        else:
            X_local = X
            y_local = y
        model = torch.nn.Sequential(
            torch.nn.Linear(2,1), torch.nn.Sigmoid())
        loss_fn = torch.nn.BCELoss()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        for ep in range(200):
            y_hat = model(X_local)
            loss = loss_fn(y_hat, y_local)
            opt.zero_grad(); loss.backward(); opt.step()
            sleep(1)
            yield "data: " + json.dumps(dict(
                epoch=ep,
                loss=round(loss.item(),4),
                acc=round(((y_hat>0.5).float()==y_local).float().mean().item(),4),
                w=[round(x,4) for x in model[0].weight.data.tolist()[0]],
                b=round(model[0].bias.data.item(),4)
            )) + "\n\n"
    return StreamingHttpResponse(
        generate(),
        content_type='text/event-stream')
