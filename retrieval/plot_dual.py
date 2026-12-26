"""Create the public-CV accuracy and CPU latency figure from the audited CSVs."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator, PercentFormatter


NAMES = {'c200': 'RiboGraph', 'compact320': 'RiboAnchor'}


def read(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def comparison_table(path):
    """Publish the README rows with display names, preserving the audited summary."""
    data = {row['method']: row for row in read(path/'summary.csv')}
    methods = ('c200', 'inductive', 'top3', 'compact128', 'compact256', 'compact320', 'fusion')
    fields = ('display_name', 'method', 'min_dim', 'max_dim', 'compound_recall100',
              'compound_recall100_sd', 'compound_recall10', 'compound_precision100',
              'compound_hit100', 'rna_recall5')
    with (path/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for key in methods:
            writer.writerow(dict(data[key], display_name=NAMES.get(key, key)))


def plot(path):
    scores = {(r['method'],int(r['fold'])):100*float(r['compound_recall100'])
              for r in read(path/'folds.csv')}
    avg = {r['method']:100*float(r['compound_recall100']) for r in read(path/'summary.csv')}
    runtime = read(path/'benchmark.csv')
    ink,blue,teal,amber = '#162F45','#526F92','#007A68','#AA530D'
    plt.rcParams.update({'font.family':['Noto Sans CJK JP','DejaVu Sans'],'font.size':11,
                         'text.color':ink,'xtick.color':ink,'ytick.color':ink})
    fig,(a,b) = plt.subplots(1,2,figsize=(12.2,4.85))
    fig.subplots_adjust(left=.075,right=.957,bottom=.25,top=.76,wspace=.29)
    fig.text(.039,.915,'化合物からRNAを検索したときの精度と時間',fontsize=18,weight='bold')
    fig.text(.039,.85,'公開5分割　｜　テスト化合物 207件　｜　RNA候補 6,129件　｜　上位100件を評価')
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='x',color='#E1E8EC',linewidth=.9)
        ax.set_axisbelow(True)
    a.set_title('各分割の Recall@100',loc='left',pad=10,fontsize=13,weight='bold')
    a.set(xticks=[40,50,60,70,80],xlim=(39,81),yticks=range(1,6),
          yticklabels=[f'Fold {i}' for i in range(1,6)],ylim=(5.65,.35))
    a.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    for i in range(1,6):
        x,y = scores['c200',i],scores['compact320',i]
        a.plot([x,y],[i,i],color='#B7CDD1',lw=3)
        a.scatter(x,i,color=blue,s=65,zorder=3,label=NAMES['c200']+'（384次元）' if i==1 else None)
        a.scatter(y,i,color=teal,s=73,zorder=3,label=NAMES['compact320']+'（320次元）' if i==1 else None)
        a.text(x-1,i,f'{x:.1f}',ha='right',va='center',color=blue)
        a.text(y+1,i,f'{y:.1f}',ha='left',va='center',color=teal)
    a.legend(ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.13),
             handlelength=1.2,handletextpad=.4,columnspacing=1)
    b.set_title('埋め込み済みクエリの検索時間と Recall@100',loc='left',pad=10,fontsize=13,weight='bold')
    b.set_xscale('log')
    b.set(xlim=(.13,13),xticks=[.2,.5,1,2,5,10],xticklabels=['0.2','0.5','1','2','5','10'],
          ylim=(52,69),yticks=[55,60,65])
    b.xaxis.set_minor_locator(NullLocator())
    b.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    b.set_xlabel('FAISSで1件を検索する時間（ms、対数目盛）',labelpad=9,color=ink)
    offsets = {'c200':(NAMES['c200'],9,-3,blue),'compact128':('128次元',-14,-17,teal),
               'compact256':('256次元',-44,9,teal),'compact320':(NAMES['compact320']+'（320次元）',7,-16,teal),
               'fusion':('混合',9,-2,amber),'top3':('圧縮前',-17,-18,blue)}
    for model,(label,dx,dy,color) in offsets.items():
        ms = median(float(r['single_query_ms']) for r in runtime if r['method']==model)
        b.scatter(ms,avg[model],s=74,color=color,zorder=3)
        b.annotate(label,(ms,avg[model]),xytext=(dx,dy),textcoords='offset points',color=color)
    fig.text(.039,.04,'時間はCPU 1スレッド、各foldの中央値の中央値。SMILESの符号化と索引の読み込みは含まない。',fontsize=10)
    fig.savefig(path/'comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',nargs='?',type=Path,default=Path('results/dual_encoder_20261218'))
    p.add_argument('--table', action='store_true', help='Also export the named comparison.csv table')
    args = p.parse_args()
    plot(args.directory)
    if args.table:
        comparison_table(args.directory)
