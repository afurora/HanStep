# %% Данные и контроль качества
from pathlib import Path
import re, json, hashlib, urllib.request, logging, warnings
from collections import Counter
import numpy as np
import pandas as pd
import jieba
jieba.setLogLevel(logging.ERROR)
import jieba.posseg as pos
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out=Path('results')
out.mkdir(exist_ok=True)
Path('data').mkdir(exist_ok=True)
base='https://raw.githubusercontent.com/'
urls={f'{s}.txt':f'CocoTan1020/CTRDG/main/{s}.txt' for s in ['train','dev','test']}
urls.update({'vocab.json':'drkameleon/complete-hsk-vocabulary/main/complete.json',
             'strokes':'skishore/makemeahanzi/master/dictionary.txt'})
for line in Path('hashes.txt').read_text().splitlines():
    digest,name=line.split()
    path=Path(name)
    if not path.exists():
        try:
            urllib.request.urlretrieve(base+urls[path.name],path)
        except OSError as e:
            path.unlink(missing_ok=True)
            raise RuntimeError('Не удалось загрузить '+base+urls[path.name]) from e
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Изменилась версия файла '+name+'. Проверьте источник и hashes.txt.')
rows=[]
for part in ['train','dev','test']:
    for i,line in enumerate(Path('data/'+part+'.txt').read_text(encoding='utf8').splitlines(),1):
        text,label=line.rsplit('\t',1)
        text=re.sub(r'\s+','',text)
        if re.search('[一-鿿]',text):
            rows.append((part,i,text,int(label)+1))
df=pd.DataFrame(rows,columns=['split','line','text','level'])
print('До удаления повторов:',len(df),'Противоречивые метки:',(df.groupby('text')['level'].nunique()>1).sum())
df=df.drop_duplicates('text').reset_index(drop=True)
print(pd.crosstab(df.level,df.split,margins=True))
# %% Сегментация, части речи, графика и грамматика
lex={w['simplified']:int(l[-1]) for w in json.loads(Path('data/vocab.json').read_text(encoding='utf8'))
     for l in w['level'] if l.startswith('old-')}
strokes={}
for line in Path('data/strokes').read_text(encoding='utf8').splitlines():
    item=json.loads(line)
    strokes[item['character']]=len(item['matches'])
assert strokes['人']==2 and strokes['学']==8
patterns=['把','被','比','越.{1,14}越','虽然.{1,40}但是','因为.{1,40}所以','如果.{1,40}就','不仅.{1,40}而且']
def features(text):
    chars=re.findall('[一-鿿]',text)
    if not chars:
        raise ValueError('Введите текст на китайском языке')
    sentences=[s for s in re.split('[。！？!?]+',text) if re.search('[一-鿿]',s)]
    pairs=[(w,t) for w,t in pos.cut(text) if re.search('[一-鿿]',w)]
    words=[w for w,t in pairs]
    n=len(words)
    levels=Counter(lex.get(w,0) for w in words)
    freq=Counter(words)
    p=np.array(list(freq.values()))/n
    values=[strokes[c] for c in chars if c in strokes]
    x=dict(chars=len(chars),sentences=len(sentences),mean_len=len(chars)/len(sentences),
           TTR=len(freq)/n,entropy=-sum(p*np.log2(p)),OOV=levels[0]/n,
           basic=(levels[1]+levels[2])/n,advanced=(levels[5]+levels[6])/n,
           strokes=np.mean(values) if values else 0,coverage=len(values)/len(chars))
    x.update({tag:sum(t.startswith(tag) for w,t in pairs)/n for tag in ['n','v','a','r','c','d','q']})
    x.update({'g'+str(i):1000*sum(len(re.findall(pattern,s)) for s in sentences)/len(chars)
              for i,pattern in enumerate(patterns)})
    return x,words
records,tokens=zip(*(features(t) for t in df.text))
X=pd.DataFrame(records)
print(tokens[0][:5],len(lex),'слов в словаре')
print(X.mean_len.describe().round(2))
# %% Частоты, устойчивость TTR и сочетания
train=df.split.eq('train')
dev=df.split.eq('dev')
test=df.split.eq('test')
y=df.level
stats=X[train].groupby(y).mean()
summary=[]
for k in range(1,7):
    docs=[tokens[i] for i in df.index[train & y.eq(k)]]
    allwords=[w for doc in docs for w in doc]
    counts=Counter(allwords)
    # Окна по 100 слов внутри подкорпуса, неполный хвост исключён.
    stats.loc[k,'STTR']=np.mean([len(set(allwords[i:i+100]))/100 for i in range(0,len(allwords)-99,100)])
    # Цифры и пунктуация разрывают пару.
    bigrams=Counter()
    marg=Counter()
    for text in df.loc[train & y.eq(k),'text']:
        for span in re.findall('[一-鿿]+',text):
            ws=[w for w,t in pos.cut(span)]
            marg.update(ws)
            bigrams.update(zip(ws,ws[1:]))
    for w,n in counts.most_common(20):
        summary.append([k,w,n,round(n*1e6/len(allwords),1)])
    dice=sorted([(2*n/(marg[a]+marg[b]),a+b,n) for (a,b),n in bigrams.items() if n>=5],reverse=True)
    print(k,'Dice, частота ≥ 5:',[(w,round(d,2)) for d,w,n in dice[:3]])
pd.DataFrame(summary,columns=['level','word','count','IPM']).to_csv(out/'frequency.csv',index=False)
stats.to_csv(out/'features.csv')
print(stats[['chars','mean_len','basic','advanced','OOV','STTR','strokes','coverage']].round(4).to_string())
# %% TF-IDF и близость подкорпусов
stop=set('的了是在有和我你他她它们也都就不很吗呢这那着过啊个')
def clean(words):
    return ' '.join(w for w in words if w not in stop)
vec=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False)
matrix=vec.fit_transform([clean(tokens[i]) for i in df.index[train]])
centers=np.vstack([np.asarray(matrix[y[train].values==k].mean(axis=0)) for k in range(1,7)])
sim=cosine_similarity(centers)
def heat(a,title,file,fmt):
    fig,ax=plt.subplots(figsize=(6,4.6))
    ax.imshow(a,cmap='Blues',vmin=0)
    ax.set(xticks=range(6),yticks=range(6),xticklabels=range(1,7),yticklabels=range(1,7),title=title)
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,format(v,fmt),ha='center',va='center',color='white' if v>a.max()*.6 else '#123451')
    fig.tight_layout()
    fig.savefig(out/file,dpi=130)
    plt.close(fig)
heat(sim,'Сходство уровней HSK по TF-IDF','similarity.png','.2f')
print(sim.round(2))
# %% Пять наборов признаков, один алгоритм
A=['chars','sentences','mean_len']
B=['basic','advanced','OOV','entropy','TTR']
C=['strokes','n','v','a','r','c','d','q']+['g'+str(i) for i in range(len(patterns))]
scores=[]
pred={}
models={}
for name,cols in dict(A=A,B=B,C=C,AB=A+B,D=A+B+C).items():
    model=RandomForestClassifier(n_estimators=160,random_state=42,n_jobs=2,class_weight='balanced')
    model.fit(X.loc[train,cols],y[train])
    models[name]=model
    for part,mask in [('dev',dev),('test',test)]:
        actual=y[mask].values
        p=model.predict(X.loc[mask,cols])
        err=abs(actual-p)
        scores.append([name,part,accuracy_score(actual,p),f1_score(actual,p,average='macro'),err.mean(),(err<=1).mean()])
        if part=='test':
            pred[name]=p
scores=pd.DataFrame(scores,columns=['model','split','accuracy','macroF1','MAE','within1'])
scores.to_csv(out/'scores.csv',index=False)
print(scores.round(4).to_string(index=False))
# %% Анализ ошибок и контроль длины
cm=confusion_matrix(y[test],pred['D'])
heat(cm,'D • строки — ответ корпуса, столбцы — прогноз','errors.png','d')
checks=df.loc[test,['line','level']].copy()
checks['chars']=X.chars
for key,p in pred.items():
    checks[key]=p
checks.to_csv(out/'predictions.csv',index=False)
print(cm)
heat(confusion_matrix(y[test],pred['AB']),'AB • строки — ответ корпуса, столбцы — прогноз','best.png','d')
for lo,hi in [(20,60),(60,150)]:
    sub=checks.query('@lo <= chars < @hi')
    print(lo,hi,len(sub),{m:round(float((sub[m]==sub.level).mean()),3) for m in ['A','D']})
for i in checks.index[checks.AB!=checks.level][:3]:
    print(df.line[i],y[i],checks.AB[i],df.text[i][:25])
# %% Прототип подбора по уровню и интересам
def recommend(level,query,limit=3):
    q=vec.transform([clean(features(query)[1])])
    similarity=cosine_similarity(q,matrix).ravel()
    pool=df[train].copy()
    pool['score']=similarity
    return pool[(pool.level==level)&(pool.score>0)].nlargest(limit,'score')
def predict(text):
    row=pd.DataFrame([features(text)[0]])
    return int(models['AB'].predict(row[A+B])[0])
for query in ['旅游 旅行 酒店 飞机','学习 学校 老师']:
    hits=recommend(3,query)
    print(query,[(int(r.line),r.text[:30]) for r in hits.itertuples()])
print('Пример прогноза:',predict('我喜欢喝茶。'))
