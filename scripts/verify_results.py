"""Offline reconstruction using paired image-level records. No model loading."""
import csv, sys, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src/statistics'))
from dda_cross_seed import joint_counts

def read(name):
    with (ROOT/'results'/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def close(x,y):
    np.testing.assert_allclose(x,np.asarray(y,float),rtol=0,atol=1e-8)

def verify():
    if not __debug__: raise RuntimeError('Run without -O')
    manifest=ROOT/'SHA256SUMS'
    if manifest.is_file():
        for entry in manifest.read_text().splitlines():
            digest,path=entry.split('  ',1)
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=digest:
                raise ValueError('Changed file: '+path)
    runs=read('training/runs.csv')
    curves=read('training/curves_data.csv')
    hashes=read('cross_dataset/inputs.csv')
    assert len(runs)==len(hashes)==9 and len(curves)==1800
    for r in runs:
        key=r['seed'],r['group']
        t=[v for v in curves if (v['seed'],v['group'])==key]
        assert len(t)==200 and max(t,key=lambda v:float(v['val_score']))['epoch']==r['best_epoch']
        h=next(v for v in hashes if (v['seed'],v['model'])==key)
        assert h['primary_sha256']==h['actual_sha256']==r['selected_checkpoint_sha256']
        w=ROOT/'checkpoints'/('seed'+key[0])/key[1]/(key[1]+'_best.pt')
        if w.exists(): assert hashlib.sha256(w.read_bytes()).hexdigest()==h['actual_sha256']
    z=np.load(ROOT/'results/decisions.npz',allow_pickle=False)
    a=z['primary_correct'].copy()
    a[:,4]=a[0,4].copy()
    b=z['test_correct']
    names=list(z['conditions'])
    seeds=list(z['seeds'])
    cells=read('cross_dataset/a2_cells.csv')
    assert len(cells)==150
    for r in cells:
        x=a if r['dataset']=='CIFAR-10.1' else b
        counts=x[seeds.index(int(r['seed'])),:3,names.index(r['condition'])].sum(-1)
        close(counts,[r[m+'_correct'] for m in z['models'][:3]])
    t,s,bt,bs=joint_counts(a[:,[3,4,0,1,2]])
    for f,idx in [('clean',[0]),('single',list(range(1,13))),('chain',list(range(13,25)))]:
        boot=np.column_stack((bt[:,idx].mean(1),bs[:,:,:,idx].mean((1,3))))/20
        point=np.r_[t[idx].mean(),s[:,:,idx].mean((0,2))]/20
        for k,metric in enumerate(['delta_t','delta_s','g_a','g_ar']):
            r=next(r for r in read('primary/family.csv') if (r['variant'],r['family'],r['metric'])==('primary',f,metric))
            close([point[k],*np.percentile(boot[:,k],[2.5,97.5])],[r['mean_pp'],r['image_p025_pp'],r['image_p975_pp']])
        if f!='clean':
            eligible=abs(t[idx])>=10
            wins=(t[idx]*s[:,0,idx].sum(0)>0)&eligible
            ref=next(r for r in read('primary/rpr.csv') if r['family']==f and r['mode']=='fixed')
            close([wins.sum(),eligible.sum()],[ref['preserved'],ref['eligible']])
            print(f,'RPR',wins.sum(),'/',eligible.sum(),'student gaps (pp)',point[1:].round(4))
    chain=a[:,:3,13:]
    ce,x,y=chain.transpose(1,0,2,3)
    counts=[(x&~ce).sum(),(ce&~x).sum(),(y&~ce).sum(),(ce&~y).sum()]
    close(counts,[5378,9634,5821,7562])
    print('Avoided harms / net difference:',counts[1]-counts[3], '/',y.sum()-x.sum())
    for j,m in enumerate(z['models'][:3]):
        p=z['confidence'][:,j,13:]
        ok=chain[:,j]
        high=p>=.90
        bins=np.minimum((p*15).astype(int),14)
        ece=sum(abs(np.where(bins==k,ok-p,0).mean(-1)) for k in range(15)).mean()
        ref=next(r for r in read('primary/calibration.csv') if (r['variant'],r['family'],r['model'])==('primary','chain',m))
        close([high.sum(),(high&~ok).sum(),ece],[ref['high'],ref['high_errors'],ref['ece']])
    close(b[0,:,names.index('noise_then_jpeg_l2')].sum(-1),[8559,8466,8577])
    print('PASS | 9 selections | 450 student cells | 12 paired image intervals | decisions and calibration')
if __name__=='__main__':
    verify()
