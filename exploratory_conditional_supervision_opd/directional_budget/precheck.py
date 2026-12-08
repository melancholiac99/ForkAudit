from common import *

def main():
    g=base_gram();out=geometry(g);out['predicted_endpoint_mse_slope_times_s0']={}
    exact=json.loads((SHARED/'geometry.json').read_text())
    assert exact['labels']==['A0','A1','F0','F1']
    # Weight the two JVPs with their own archived gradient export's exact norms/dots.
    gj=g.copy();gj[:4,:4]=exact['gram']
    for f in (0,1):
        a=np.load(SHARED/f'A{f}.npz');b=np.load(SHARED/f'F{f}.npz')
        np.testing.assert_array_equal(a['state'],b['state'])
        old,t,ix,near,_=load_panel(a['state'])
        for l in LAMBDAS:
            v=coeff(gj,f,l)
            step=S0*(a['pairs'].astype(float)*v[f]+b['pairs'].astype(float)*v[2+f])
            y=scores(old,t,step,ix)['linear']
            out['predicted_endpoint_mse_slope_times_s0'][trial(f,l,1)]=dict(all=y.mean(),near=y[near].mean())
    (HERE/'base_precheck.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
