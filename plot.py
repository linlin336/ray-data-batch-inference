"""Regenerate slides-ready figures from validated results."""
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from analyze import union
fonts={x.name for x in font_manager.fontManager.ttflist}
for f in ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','SimHei'):
    if f in fonts:
        plt.rcParams['font.family']=f
        break
plt.rcParams.update({'font.size':12,'axes.unicode_minus':False})
ink='#172f49'
muted='#51677c'
blue='#3365ad'
teal='#007e74'
orange='#bf5827'
gray='#698298'
folder=Path(sys.argv[1])
p=folder/'figures'
p.mkdir(exist_ok=True)
m=pd.read_csv(folder/'summary.csv').set_index(['mode','g','w','b'])
def row(mode='A2',g=2,w=4,b=32): return m.loc[(mode,g,w,b)]
def style(ax,title):
    ax.set_title(title,loc='left',pad=12,color=ink,fontsize=15,weight='bold')
    for s in ax.spines.values(): s.set_visible(False)
    ax.grid(axis='y',color='#dce5ed',lw=.8)
    ax.tick_params(length=0,pad=5,colors=muted)
    ax.set_axisbelow(True)
def bars(ax,title,labels,rs,colors):
    style(ax,title)
    y=np.array([x.ips for x in rs])
    hi=np.array([x.ips_max for x in rs])
    lo=np.array([x.ips_min for x in rs])
    xx=np.arange(len(rs))
    ax.bar(xx,y,.58,color=colors)
    ax.errorbar(xx,y,yerr=[y-lo,hi-y],color=ink,capsize=5,lw=1.3,fmt='none')
    for i,v in enumerate(y):
        ax.text(i,hi[i]+max(hi)*.035,f'{v:.1f}',ha='center',fontsize=11,color=ink)
    ax.set_xticks(xx,labels)
    ax.set_ylim(0,hi.max()*1.22)
def title(fig,head,sub):
    fig.text(.055,.932,head,fontsize=23,weight='bold',color=ink)
    fig.text(.055,.881,sub,fontsize=12,color=muted)
def foot(fig,t):
    fig.text(.055,.03,t,color=muted,fontsize=11)
fig,ax=plt.subplots(2,2,figsize=(15,9))
fig.subplots_adjust(top=.79,bottom=.119,left=.075,right=.97,hspace=.57,wspace=.19)
title(fig,'Ray Data 批量推理  |  端到端吞吐量','CIFAR-10 测试集 5,000 张  /  ResNet-50 FP16  /  共享 RTX A6000  /  单位为张每秒，柱高为中位数，误差线为最小至最大值')
bars(ax[0,0],'E1    执行模式对照',['串行 1 卡','阶段 1 卡','流水 1 卡','阶段 2 卡','流水 2 卡'],
     [row('A0',1,1),row('A1',1),row(g=1),row('A1'),row()],[gray,blue,teal,blue,teal])
bars(ax[0,1],'E2    流水线扩展性  /  W=4，B=32',['1 卡','2 卡','3 卡'],[row(g=i) for i in [1,2,3]],teal)
bars(ax[1,0],'E3    预处理并发上限  /  双卡，B=32',[f'W={i}' for i in [1,2,4,8]],[row(w=i) for i in [1,2,4,8]],blue)
bars(ax[1,1],'E4    每卡批大小上限  /  双卡，W=4',[f'B={i}' for i in [8,16,32,64,128]],
     [row(b=i) for i in [8,16,32,64,128]],blue)
foot(fig,'各组使用相同输入，每组运行 3 次。计时含 Actor 创建、加载与预热、结果写出。串行仅作参考。共享 GPU 上的吞吐波动包含其他作业的影响。')
fig.savefig(p/'throughput.png',dpi=165)
plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(15,6))
fig.subplots_adjust(top=.73,bottom=.2,left=.08,right=.965,wspace=.22)
title(fig,'每卡显存与对象存储峰值','双卡 Ray Data 流水线  /  预处理并发上限 4  /  显存取所有重复、所有参与卡中的最大值')
style(ax[0],'单卡显存  /  MiB')
xx=np.arange(5)
rs=[row(b=b) for b in [8,16,32,64,128]]
for key,color,label in [('max_active_mib',ink,'推理期间进程采样'),('max_reserved_mib',teal,'PyTorch 预留'),('max_alloc_mib',orange,'PyTorch 分配')]:
    vals=[r[key] for r in rs]
    ax[0].plot(xx,vals,'o-',color=color,lw=2.5,label=label)
    for i,v in enumerate(vals):
        ax[0].annotate(f'{v:.0f}',(i,v),xytext=(0,8 if key!='max_alloc_mib' else -17),textcoords='offset points',ha='center',color=color,fontsize=10)
ax[0].set(xticks=xx,xticklabels=[f'B={i}' for i in [8,16,32,64,128]],ylim=(0,max(r.max_active_mib for r in rs)*1.2))
ax[0].legend(frameon=False,loc='upper left',fontsize=10)
style(ax[1],'Ray 对象存储  /  峰值中位数，MiB')
vals=[r.store_mib for r in rs]
ax[1].bar(xx,vals,color=blue,width=.56)
for i,v in enumerate(vals): ax[1].text(i,v+20,f'{v:.0f}',ha='center',color=ink)
ax[1].set(xticks=xx,xticklabels=[f'B={i}' for i in [8,16,32,64,128]],ylim=(0,max(vals)*1.22))
foot(fig,'显存三条线含义不同，不能相加。进程峰值按约 200 ms 间隔采样，可能低估瞬时峰值。Ray 对象存储使用主机内存。')
fig.savefig(p/'memory.png',dpi=165)
plt.close(fig)
if len(sys.argv)<3: sys.exit()
warm=Path(sys.argv[2])
def sample(path,mode):
    tab=pd.read_csv(path/'metrics.csv')
    tab=tab[(tab.g==1)&(tab.w==4)&(tab.b==32)&(tab['mode']==mode)].sort_values('seconds')
    a=tab.iloc[len(tab)//2]
    df=pd.read_csv(path/(a.run+'.csv'))
    return df,a
fig,axes=plt.subplots(4,1,figsize=(15,8))
fig.subplots_adjust(top=.78,bottom=.15,left=.21,right=.965,hspace=.42)
title(fig,'单卡执行时间线  |  CPU 预处理与 GPU 推理何时重叠','各取耗时居中的一次运行  /  绿色为 CPU 预处理，蓝色为 GPU 推理调用，橙色为模型初始化与预热  /  灰线标记端到端结束')
for ax,(folder0,mode,label) in zip(axes,[(folder,'A1','新建 Actor · 阶段式'),(folder,'A2','新建 Actor · 流水线'),(warm,'A1','常驻模型 · 阶段式'),(warm,'A2','常驻模型 · 流水线')]):
    df,a=sample(folder0,mode)
    for k,c,y in [('cpu',teal,1),('gpu',blue,0)]:
        spans=[(x-a.start,z-x) for x,z in union(df,k)]
        ax.broken_barh(spans,(y-.31,.62),facecolors=c)
    if folder0==folder:
        start=df.init.min()-a.start
        ax.broken_barh([(start,df.ready.max()-a.start-start)],(-.31,.62),facecolors=orange)
    ax.axvline(a.seconds,color=gray,lw=1.5,ls='--')
    ax.text(a.seconds+.12,.4,f'{a.seconds:.2f} s',color=ink)
    ax.text(-.085,.44,label,transform=ax.transAxes,ha='right',fontsize=12,color=ink)
    ax.set(yticks=[0,1],yticklabels=['GPU','CPU'],ylim=(-.6,1.6))
    ax.grid(axis='x',color='#dce5ed',lw=.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0,colors=muted)
limit=max(ax.get_xlim()[1] for ax in axes)+.7
for ax in axes: ax.set_xlim(0,limit)
axes[-1].set_xlabel('距作业开始时间（秒）',color=muted)
foot(fig,'GPU 区间含传输、归一化、前向和回传。常驻组采用 Ray Data 迭代器与一个常驻 Ray Core Actor，只在同组内比较。')
fig.savefig(p/'timeline.png',dpi=165)
