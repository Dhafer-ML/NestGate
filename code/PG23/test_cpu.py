"""Small synthetic test, no project, GPU or medical data needed."""
import tempfile
from pathlib import Path
from report import *
def test():
    g=np.zeros((16,16),bool)
    g[:4,:4]=True
    rows={}
    for a in 'AT':
        records=[]
        for j in range(20):
            for positive in [True,False]:
                ground=g & positive
                p=ground.astype(float)*.98
                if a=='A':p[2:]=0
                records.append(dict(patient=str(j),diagnosis='malignant' if j<15 else 'benign',fold=j%5,gtpx=int(ground.sum()),score=topk(p),soft=p[ground].sum(),**check_case(ground,p,p)))
        rows[a]=pd.DataFrame(records)
    with tempfile.TemporaryDirectory() as td:
        z=compare(rows,'T',Path(td))
        require(z['gain']==.5 and z['arm']=='T' and z['precision_delta']==0,'pairing')
        require(patients(rows['A'],30).dice.mean().round(5)==round(2/3,5),'positive Dice')
        require(check_case(g,np.zeros_like(g),g)['empty']==16,'empty')
        require(check_case(g,~g,g)['wrong']==16,'wrong')
        require(stats(patients(rows['A'],30,2))['detected']==0,'gate')
    print('Synthetic report OK')
if __name__=='__main__':test()
