"""Regenerate the data graphics and tables with Python 3.9+ and the standard library."""
from pathlib import Path
import csv, json, math
from decimal import Decimal, ROUND_HALF_UP
D=Path('data')
P=Path('figs')
P.mkdir(exist_ok=True)
def read(n):
    with (D/(n+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def fetch(seq,**keys):
    a=[r for r in seq if all(r[k]==str(v) for k,v in keys.items())]
    assert len(a)==1, (keys,len(a))
    return a[0]
def num(x,places=2):
    return format(Decimal(str(round(float(x),9))).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP),'f')
def pct(x):return num(100*float(x))
def put(name,rows):
    (P/(name+'.tex')).write_text('\n'.join(rows)+'\n')
def table(name,rows):
    put(name,[' & '.join(map(str,r))+r' \\' for r in rows])
m=['base','dense','cyclic','random','static']
labels=['Base','Dense-CPT',r'\rotmodel',r'\ranmodel','Static-CPT']
order=[0,1,4,3,2]
variants=[(3,'random'),(2,'rotate')]
names=['Base','Dense-CPT','Rotate-CPT','Random-CPT','Static-CPT']
recent=read('matched')
ab=read('AB_D1')
def get(j,p,k='a1',n=4096):
    return fetch(recent,model=m[j],policy=p,length=n,task=k,subset='calibrated' if k=='b' else 'all')
def val(j,p,k='a1',n=4096):
    r=get(j,p,k,n)
    return float(r['acc'])*100 if k=='b' else float(r['ppl'])
def start(h,bg=None):
    global g
    g=[r'\begin{tikzpicture}[x=1mm,y=1mm,every node/.style={inner sep=0pt,text=ink,font=\sffamily\fontsize{9.5}{11}\selectfont}]',
       rf'\path[use as bounding box] (0,0) rectangle (161,{h});']
    if bg:rect(0,0,161,h,bg)
def end(name):put(name,g+[r'\end{tikzpicture}'])
def rect(x,y,w,h,c):g.append(rf'\fill[{c}] ({x:.3f},{y:.3f}) rectangle ++({w:.3f},{h:.3f});')
def tx(x,y,s,anchor='west',color='ink',font=''):
    g.append(rf'\node[anchor={anchor},text={color}] at ({x:.3f},{y:.3f}) {{{font} {s}}};')
def ln(x,y,u,v,c='rule',extra=''):
    g.append(rf'\draw[{c},{extra}] ({x:.3f},{y:.3f}) -- ({u:.3f},{v:.3f});')
def dot(x,y,c='teal',sz=1.3):
    g.append(rf'\fill[{c}] ({x:.3f},{y:.3f}) circle[radius={sz}mm];')
bold=r'\bfseries'
sm=r'\fontsize{8.5}{10}\selectfont'
# Cover. Display counts for EM to make rare events visible.
start(63,'fog')
rect(118,0,43,63,'wash')
tx(4,55,'Checkpoint','west','ink',bold)
tx(4,48,'Training policy','west','slate')
for x,heading,k,top in [(38,'Perplexity','a1',130),(79,r'Four-choice (\%)','b',80),(120,r'Exact Match (\%)','em',1)]:
    tx(x+19,55,heading,'center','ink',bold)
    for col,(policy,title) in enumerate([(('recent','Recent') if k=='em' else ('random-32','RandomKV')),('rotate-32','RotateKV')]):
        a=x+col*20
        tx(a+9,48,title,'center','slate')
        for row,j in enumerate([0,3,2]):
            y=38-13*row
            c='slate' if j==0 else 'teal'
            if x==38 and col==0:
                tx(4,y-1,labels[j],'west',c,bold)
            if k=='em':
                v=float(get(j,policy,'b')['em'])
                n=400 if policy=='recent' else 1200
                assert math.isclose(v*n,round(v*n),abs_tol=1e-7)
                tx(a+9,y+.7,pct(v),'center',c,bold)
                tx(a+9,y-4.6,f'{round(v*n)} / {n:,}','center','slate',sm)
                continue
            v=val(j,policy,k)
            tx(a+9,y+.7,num(v,3 if k=='a1' else 2),'center',c,bold)
            rect(a+1,y-5,16,2.2,'rule!55')
            rect(a+1,y-5,16*v/top,2.2,c)
            if k=='b':
                tick=a+1+16*25/top
                ln(tick,y-6,tick,y-1.9,'red','line width=.8pt')
ln(77,4,77,59)
ln(4,44,157,44)
end('opening')
# The response scores use the two evidence-bearing variants of each test pair.
audit=json.loads((D/'generation.json').read_text())
assert (audit['pairs'],audit['length'],len(audit['rows']))==(200,4096,25)
def response(j,policy):
    name=policy.split('-')[0]
    seeds=[101,102,103] if name=='rotate' else [0]
    group=[r for r in audit['rows'] if r['model']==m[j] and r['policy']==name]
    assert sorted(r['seed'] for r in group)==seeds
    assert all(r['versions']==400 and r['budget']==(32 if name=='rotate' else 0) for r in group)
    n=400*len(group)
    em=sum(r['exact'] for r in group)/n
    acc=sum(r['choice_credit'] for r in group)/n
    summary=get(j,policy,'b')
    assert int(summary['n'])==200
    rows=[summary]
    if name!='recent':
        other=fetch(ab,model=names[j],sample='main',task='b',length=4096,
                    policy=name,remote_budget='full' if name=='dense' else '32')
        assert int(other['count'])==200
        rows.append(other)
    for r in rows:
        assert abs(float(r['acc'])-acc)<1e-8 and abs(float(r['em'])-em)<1e-8
    if name=='rotate':
        assert sum(r['both_exact'] for r in group)==0
        gain=100*(em-float(get(j,'recent','b')['em']))
        assert abs(gain-float(summary['em_gain_pp']))<1e-8
        if j in (2,3):assert float(summary['em_gain_pp_lo'])<=0<=float(summary['em_gain_pp_hi'])
    return pct(em)
policies=['dense','recent','static-32','random-32','rotate-32','random-128','rotate-128']
for task,out in [('a1','cross'),('b','retrieval')]:
    rows=[]
    for j in order:
        row=[(r'\brow\bfseries ' if j in (2,3) else '')+labels[j]]
        for policy in policies:
            v=val(j,policy,task)
            if policy!='recent':
                r=fetch(ab,model=names[j],sample='main',task=task,length=4096,
                        policy=policy.split('-')[0],remote_budget=policy.split('-')[-1] if policy!='dense' else 'full')
                assert abs(v-(float(r['ppl']) if task=='a1' else 100*float(r['acc'])))<1e-6
            row.append(num(v,3 if task=='a1' else 2))
        if task=='b':
            row.extend(r'\cellcolor{wash}'+response(j,p) for p in ('dense','recent','rotate-32'))
        rows.append(row)
    table(out,rows)
sets=[('a1',1024),('a1',2048),('a1',4096),('a2',4096),('a2',8192)]
start(55)
tx(0,51,'Set / length','west','slate',bold)
for off,(j,_) in enumerate(variants):
    x=32+66*off
    tx(x+29,51,labels[j],'center','ink',bold)
    for u in (0,.1,.2,.3,.4):
        xx=x+145*u
        ln(xx,8,xx,46,'rule','line width=.45pt')
        tx(xx,4,num(u,1),'center','slate',sm)
    for i,(k,n) in enumerate(sets):
        y=42-i*7.6
        if not off:tx(0,y,k.upper()+f'  /  {n:,}')
        for b,c,dy in [(32,'teal',1.35),(128,'red',-1.35)]:
            if n<4096 and b==128:continue
            r=get(j,'rotate-'+str(b),k,n)
            v,l,h=[float(r['nll_saved'+z]) for z in ('','_lo','_hi')]
            assert 0<l<v<h<.4 and math.isclose(math.log(val(j,'recent',k,n)/float(r['ppl'])),v,abs_tol=1e-6)
            ln(x+145*l,y+dy,x+145*h,y+dy,c,'line width=1.1pt')
            if b==32:dot(x+145*v,y+dy,c,1.1)
            else:rect(x+145*v-.95,y+dy-.95,1.9,1.9,c)
end('savings')
rows=[]
for k,n in sets[2:]:
    for j,policy in variants:
        row=[f'{k.upper()} / {n:,}',labels[j],num(val(j,'recent',k,n))]
        for b in (32,128):row.append(num(val(j,f'{policy}-{b}',k,n)))
        for b in (32,128):
            r=get(j,f'{policy}-{b}',k,n)
            assert math.isclose(100*(1-float(r['ppl'])/val(j,'recent',k,n)),float(r['ppl_reduction_pct']),abs_tol=1e-6)
            row.append(num(r['ppl_reduction_pct'],1)+r'\%')
        rows.append(row)
table('long',rows)
start(57)
h1=read('H1')
tx(0,53,'Checkpoint','west','ink',bold)
tx(43,53,'Indirect gain (percentage points)','west','ink',bold)
tx(159,53,r'Estimate and 95\% CI','east','ink',bold)
for i in range(7):
    x=43+10.6*i
    ln(x,8,x,48,'slate' if i==0 else 'rule')
    tx(x,4,str(i),'center','slate',sm)
for i,j in enumerate(order):
    y=44-i*8
    c='teal' if j in (2,3) else 'slate'
    tx(0,y,labels[j],'west',c,bold if j in (2,3) else '')
    r=fetch(h1,model=names[j])
    v,l,h=[float(r[t]) for t in ['indirect_gain','gain_lo','gain_hi']]
    assert abs(float(r['indirect'])-float(r['no_evidence'])-v)<1.e-6
    ln(43+10.6*l,y,43+10.6*h,y,c,'line width=1.1pt')
    dot(43+10.6*v,y,c)
    tx(159,y,f'{num(v)}   [{num(l)}, {num(h)}]','east',c,bold if j in (2,3) else '')
end('indirect')
d2=read('D2')
start(62)
for j,(key,title) in enumerate([('coverage',r'History covered (\%)'),('hit_rate',r'Answer visited (\%)')]):
    x0=51*j+8
    tx(x0-7,58,title,'west','ink',bold)
    for v in range(0,51,10):
        y=13+.64*v
        ln(x0,y,x0+37.5,y,'rule','line width=.45pt')
        tx(x0-1.5,y,str(v),'east','slate',sm)
    for pol,c,shape in [('rotate','teal','dot'),('random','red','square')]:
        prev=None
        for i,t in enumerate([0,1,2,4,8,16]):
            sel=dict(G=4,policy=pol if t else 'rotate',T=t)
            v=float(fetch(d2,model=names[2],**sel)[key])
            assert abs(v-float(fetch(d2,model=names[3],**sel)[key]))<1e-9
            x=x0+7.5*i;y=13+64*v
            if prev:ln(*prev,x,y,c,'line width=.95pt'+(',densely dashed' if pol=='random' else ''))
            if shape=='dot':dot(x,y,c,1.05)
            else:g.append(rf'\draw[{c},line width=.6pt] ({x-1.35},{y-1.35}) rectangle ++(2.7,2.7);')
            if pol=='rotate':tx(x,8.5,str(t+1),'center','slate',sm)
            prev=x,y
    tx(x0+19,3,'Query positions with reads','center','slate',sm)
ln(9,51,16,51,'red','line width=.9pt,densely dashed')
g.append(r'\draw[red,line width=.65pt] (11.2,49.7) rectangle ++(2.6,2.6);')
tx(19,51,'RandomKV','west','red')
ln(59,51,66,51,'teal','line width=.9pt')
dot(62.5,51,'teal',1.05)
tx(69,51,'RotateKV','west','teal')
ln(100,3,100,60)
tx(105,58,'Accuracy difference','west','ink',bold)
tx(105,51,r'RotateKV $-$ RandomKV','west','slate')
for x in [-2,0,2]:
    xx=132+11.8*x
    ln(xx,10,xx,37,'slate' if x==0 else 'rule','line width=.5pt')
    tx(xx,6,str(x),'center','slate',sm)
for i,(j,_) in enumerate(variants):
    y=34-19*i
    r=fetch(d2,model=names[j],G=4,policy='rotate',T=16)
    v,l,h=[float(r['random_gap_pp'+suffix]) for suffix in ('','_lo','_hi')]
    r2=fetch(d2,model=names[j],G=4,policy='random',T=16)
    assert math.isclose(v,100*(float(r['accuracy'])-float(r2['accuracy'])),abs_tol=1e-7)
    rect(104,y+3,56,8,'white')
    tx(105,y+7,labels[j],'west','ink',bold)
    tx(159,y+7,('$+' if v>0 else '$')+num(v)+'$','east','teal',bold)
    ln(132+11.8*l,y,132+11.8*h,y,'teal','line width=1pt')
    dot(132+11.8*v,y,'teal')
end('readout')
bench=json.loads((D/'benchmark.json').read_text())
controls=json.loads((D/'benchmark-controls.json').read_text())
rows=[]
for t,k in [('ARC-Easy','arc_e'),('ARC-Challenge','arc_c'),('PIQA','piqa'),('HellaSwag','hella_parquet'),('MMLU','mmlu')]:
    row=[t]
    for mode in ['dense','s32']:
        scores={a:bench[k][a+'-'+mode]['score'] for a in ['base','dense','cyclic']}
        for a in ['random','static']:
            rec=controls[a]['results'][k][mode]
            scores[a]=rec['score']
            for ref in ['base','dense','cyclic']:
                assert abs(scores[a]-scores[ref]-rec['vs_'+ref][0])<1e-7
        row.extend(num(scores[a]) for a in ['base','dense','static','random','cyclic'])
    rows.append(row+[num(100*bench[k]['base-s32']['exposure'][0],1)])
table('bench',rows)
for n in ('a1','b'):
    row=fetch(read('paired'),model='Rotate-CPT',task=n,sample='main',length=4096,minus='base-CPT')
    tests=json.loads((D/'contrasts.json').read_text())['tests']
    contrast=tests[n+'_absolute']['base']
    field='NLL' if n=='a1' else 'acc_pp'
    factor=-1 if n=='a1' else 100
    assert math.isclose(float(row[field]),factor*contrast['mean'],abs_tol=1e-8)
    assert contrast['n']==int(get(2,'rotate-32',n)['n'])
    print(n,contrast['n'],'paired units, base contrast verified')
print('Generated panels and tables.')
