import numpy as np
import torch
from src.dataset import inputs,make_mask,batch,load
from src.models import Reconstructor


def test_hidden_target_cannot_change_input():
    rng=np.random.default_rng(3)
    y=rng.normal(size=256).astype('float32')
    for kind in ('random','block'):
        m=make_mask(256,kind,.3,rng)
        altered=y.copy(); altered[~m]=1e6
        a,c,s=inputs(y,m); b,cc,ss=inputs(altered,m)
        np.testing.assert_array_equal(a,b)
        assert c==cc and s==ss and (~m).sum()==77


def test_mask_and_batch_reproducible():
    y=np.ones((4,256),dtype='float32')
    a=batch(y,5); b=batch(y,5)
    for x,z in zip(a,b): np.testing.assert_array_equal(x,z)
    assert np.isfinite(a[0]).all()


def test_models_have_gradients_and_preserve_observations():
    torch.set_num_threads(2)
    y=np.random.default_rng(7).normal(size=(3,256)).astype('float32')
    x,t,m=batch(y,1)
    xx=torch.from_numpy(x)
    for kind,use_mask in [('mlp',True),('cnn',True),('cnn',False)]:
        model=Reconstructor(kind,use_mask)
        assert sum(p.numel() for p in model.parameters())<100000
        pred=model(xx)
        np.testing.assert_array_equal(pred.detach().numpy()[m],x[:,0][m])
        hidden=torch.from_numpy(~m)
        loss=((pred-torch.from_numpy(t))[hidden]**2).mean(); loss.backward()
        assert torch.isfinite(loss)
        assert model.net[-1].weight.grad.abs().sum()>0
