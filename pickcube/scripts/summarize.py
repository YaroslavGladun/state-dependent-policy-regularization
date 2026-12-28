"""Generate auditable CSV, scientific figures, and Ukrainian result notes."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports';OUT.mkdir(exist_ok=True)
LABELS={'dit':'Depth DiT','direct_bc':'Direct depth BC','state_distill':'Distilled state teacher','ppo_anchor':'PPO + anchor',
        'ppo_no_anchor':'PPO without anchor','ppo_scratch':'PPO from scratch',
        'depth_dagger':'Depth DAgger after PPO','depth_bc':'Depth BC after PPO','depth_no_ppo':'Depth DAgger without PPO'}
ORDER=list(LABELS)


def wilson(k,n):
    if not n:return (None,None)
    z=1.959963984540054;p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h,c+h


def main():
    cfg=json.loads((ROOT/'configs/protocol.json').read_text());rows=[];hashes=defaultdict(set)
    initial_reference={};max_initial_difference=0.;paired=True
    atol=cfg['initial_state_pairing_absolute_tolerance']
    for path in sorted((ROOT/'runs').glob('seed_*/eval/*/*/complete.json')):
        m=json.loads(path.read_text())
        if not m.get('complete'):continue
        a=m['config'];n=m['episodes'];k=m['success_once'];lo,hi=wilson(k,n)
        row={'policy':a['policy'],'seed':a['seed'],'condition':a['condition'],'episodes':n,
             'success_once_count':k,'success_at_end_count':m['success_at_end'],
             'success_once_rate':k/n,'success_at_end_rate':m['success_at_end']/n,
             'wilson_95_low_conditional':lo,'wilson_95_high_conditional':hi,
             'checkpoint_sha256':m['checkpoint_sha256']}
        rows.append(row)
        initial=np.load(path.parent/'traces.npz')['initial_state']
        for batch in range(a['batches']):
            key=a['batch_seed']+batch;x=initial[batch*64:(batch+1)*64]
            if key not in initial_reference:initial_reference[key]=x.copy()
            difference=float(np.max(np.abs(x-initial_reference[key])))
            max_initial_difference=max(max_initial_difference,difference)
            paired=paired and bool(np.allclose(x,initial_reference[key],rtol=0,atol=atol))
        for line in (path.parent/'episodes.jsonl').read_text().splitlines():
            e=json.loads(line);hashes[e['batch_seed']].add(e['initial_batch_sha256'])
    if rows:
        with (OUT/'per_seed_results.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    paired=paired if initial_reference else None
    group=defaultdict(list)
    for row in rows:group[(row['policy'],row['condition'])].append(row)
    aggregate=[]
    for (policy,condition),rs in sorted(group.items()):
        r={'policy':policy,'condition':condition,'seeds_completed':len(rs),'seeds_planned':len(cfg['seeds']),
           'complete_group':set(x['seed'] for x in rs)==set(cfg['seeds'])}
        for metric in ['success_once_rate','success_at_end_rate']:
            vals=[x[metric] for x in rs];r[metric+'_mean']=float(np.mean(vals))
            r[metric+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        aggregate.append(r)
    effects=[]
    for label,treated,control in [('PPO effect on final depth student','depth_dagger','depth_no_ppo'),
                                  ('Approach anchor effect','ppo_anchor','ppo_no_anchor'),
                                  ('Initialization effect at equal added RL budget','ppo_no_anchor','ppo_scratch'),
                                  ('Student occupancy effect','depth_dagger','depth_bc')]:
        a={r['seed']:r for r in group.get((treated,'clean'),[])}
        b={r['seed']:r for r in group.get((control,'clean'),[])}
        seeds=sorted(a.keys()&b.keys());d=[a[s]['success_once_rate']-b[s]['success_once_rate'] for s in seeds]
        effects.append({'comparison':label,'seeds':seeds,'per_seed_difference':d,
                        'mean':float(np.mean(d)) if d else None,'sd':float(np.std(d,ddof=1)) if len(d)>1 else None})
    costs=[]
    for path in sorted([*(ROOT/'runs').glob('**/complete.json'),*(ROOT/'runs').glob('**/interrupted.json')]):
        if '/eval/' in str(path):continue
        r=json.loads(path.read_text());costs.append({'run':str(path.parent.relative_to(ROOT)),
            'env_steps':r.get('env_steps',0),'updates':r.get('updates'), 'wall_seconds':r.get('wall_seconds'),
            'status':'complete' if r.get('complete') else 'interrupted',
            'kind':r.get('kind','training')})
    repeat=json.loads((ROOT/cfg['technical_repeat_record']).read_text()) if cfg.get('technical_repeat_record') else None
    demo_file=ROOT/'data/source_demos/complete.json'
    demo_cost=json.loads(demo_file.read_text()).get('env_steps') if demo_file.exists() else None
    result={'aggregate':aggregate,'effects':effects,'paired_initial_states_verified':paired,
            'initial_hash_counts':{str(k):len(v) for k,v in hashes.items()},'costs':costs,
            'test_results_available':bool(rows),'seeds':cfg['seeds'],
            'initial_state_pairing_absolute_tolerance':atol,
            'maximum_initial_state_absolute_difference':max_initial_difference if initial_reference else None,
            'protocol_version':cfg['protocol_version'],'technical_repeat':repeat,
            'demonstration_generation_env_steps':demo_cost}
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    lines=['# Результати симуляційних експериментів','',
        'Бенчмарк **ManiSkill3 PickCube-v1**, GPU PhysX, Franka Panda. Основний показник — стандартний успіх хоча б один раз за 50 кроків; додатковий — успіх наприкінці епізоду.','',
        'Тестові початкові стани збігаються між моделями з наперед заданим абсолютним допуском '+str(atol)+': '+('так' if hashes and paired else 'перевірка ще не завершена або виявлено розбіжності')+'. Побайтові хеші зберігаються окремо; вони не замінюють числову перевірку.','',
        'Результати нижче включають лише завершені оцінювання. Поки немає всіх трьох seed, група залишається попередньою.','',
        '| Модель | Seed | Успіх протягом епізоду | Успіх наприкінці |','|---|---:|---:|---:|']
    for name in ORDER:
        for r in sorted(group.get((name,'clean'),[]),key=lambda r:r['seed']):
            lines.append(f"| {LABELS[name]} | {r['seed']} | {r['success_once_count']}/{r['episodes']} | {r['success_at_end_count']}/{r['episodes']} |")
    if not rows:lines+=['','Тестова серія ще не завершена. Числових наукових висновків поки немає.']
    if aggregate:
        lines+=['','## Середні між незалежними навчаннями','','| Модель | Умова | Seed | Успіх, середнє ± SD |','|---|---|---:|---:|']
        for r in aggregate:
            sd=r['success_once_rate_sd'];val=f"{100*r['success_once_rate_mean']:.1f}%"
            if sd is not None:val+=f" ± {100*sd:.1f} в.п."
            if not r['complete_group']:val+=' (попередньо)'
            lines.append(f"| {LABELS[r['policy']]} | {r['condition']} | {r['seeds_completed']}/3 | {val} |")
    if repeat:
        lines+=['','## Технічний повтор','',
            'Це серія за протоколом '+cfg['protocol_version']+'. Попередню повну серію 1.1 збережено у `'+repeat['archive']+'`. Фінальний аудит виявив застарілу контактну ознаку захоплення після reset. У виправленій версії вона дорівнює нулю лише в початковому спостереженні стандартного PickCube. Фізику, нагороду, горизонт, бюджети, seed та гіперпараметри не змінено.',
            '', 'Поправку зроблено після доступу до попередніх тестових результатів; це технічне виправлення, а не нове попереднє планування. Повторено весь корпус демонстрацій, усі 27 основних навчань і всі 72 оцінювання; до їх завершення висновки залишаються попередніми. Ваги спільного допоміжного експерта залишено ідентичними. Результати двох версій не об’єднуються. Витрати попередньої серії окремо збережено в `results.json` → `technical_repeat.old_series_compute`.']
    lines+=['','## Межі висновків','',
        'Усі висновки стосуються симуляції одного бенчмарку. Три training seed умовні щодо спільного допоміжного експерта і корпусу демонстрацій. Seed є одиницею повторення навчання; 512 епізодів усередині seed не утворюють 512 незалежних повторів методу.',
        '', 'Warm-start і scratch мають однаковий додатковий PPO-бюджет, але різні витрати на попереднє навчання. Витрати допоміжного експерта, DiT і дистиляції наведено в `results.json`. Curriculum, безпека реального робота і пряме RL-донавчання diffusion policy цією серією не досліджуються.',
        '', 'Для всіх методів використано фінальні checkpoints за фіксованим бюджетом. Негативні результати не відкидаються. Кадри обрано за фіксованими індексами епізодів, без добору за успішністю.']
    (OUT/'SUMMARY_UK.md').write_text('\n'.join(lines)+'\n')
    plots(group,aggregate)
    print(json.dumps({'evaluations':len(rows),'paired_initial_states_verified':paired,'groups':len(aggregate)}))
    if hashes and not paired:raise RuntimeError('Initial states mismatch: do not use paired comparisons before review')


def plots(group,aggregate):
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    nominal=[r for r in aggregate if r['condition']=='clean']
    if nominal:
        nominal.sort(key=lambda r:ORDER.index(r['policy']))
        fig,ax=plt.subplots(figsize=(8,4.5));xs=np.arange(len(nominal))
        ax.bar(xs,[100*r['success_once_rate_mean'] for r in nominal],color='#4477aa',alpha=.8,
               yerr=[100*(r['success_once_rate_sd'] or 0) for r in nominal],capsize=3)
        for i,r in enumerate(nominal):
            vals=[100*x['success_once_rate'] for x in group[(r['policy'],'clean')]]
            ax.scatter(i+np.linspace(-.10,.10,len(vals)),vals,color='black',s=20,zorder=3)
        ax.set_xticks(xs,[LABELS[r['policy']] for r in nominal],rotation=28,ha='right');ax.set_ylabel('Success within 50 steps (%)');ax.set_ylim(0,105)
        fig.tight_layout();fig.savefig(OUT/'nominal_success.pdf');fig.savefig(OUT/'nominal_success.png',dpi=180);plt.close(fig)
    for filename,variants,xfield,xlabel in [('ppo_learning',['ppo_anchor','ppo_no_anchor','ppo_scratch'],'env_steps','Additional PPO environment steps'),
                                          ('depth_learning',['depth_dagger','depth_bc','depth_no_ppo'],'env_steps','Labelled simulation steps')]:
        fig,ax=plt.subplots(figsize=(6.5,3.8));any_data=False
        for variant in variants:
            curves=defaultdict(list)
            for p in (ROOT/'runs').glob(f'seed_*/{variant}/metrics.jsonl'):
                for line in p.read_text().splitlines():
                    try:r=json.loads(line)
                    except json.JSONDecodeError:continue
                    if r.get('stage')=='development':curves[r[xfield]].append(100*r['success_once'])
            if curves:
                any_data=True;xs=sorted(curves);mean=np.array([np.mean(curves[x]) for x in xs]);sd=np.array([np.std(curves[x],ddof=1) if len(curves[x])>1 else 0 for x in xs])
                line,=ax.plot(xs,mean,label=LABELS[variant]);ax.fill_between(xs,mean-sd,mean+sd,color=line.get_color(),alpha=.15)
        if any_data:
            ax.set_xlabel(xlabel);ax.set_ylabel('Development success (%)');ax.set_ylim(0,105);ax.legend(fontsize=8);fig.tight_layout()
            fig.savefig(OUT/(filename+'.pdf'));fig.savefig(OUT/(filename+'.png'),dpi=180)
        plt.close(fig)
    source=ROOT/'runs/seed_17/eval/depth_dagger/clean/depth_fixed_episodes.npz'
    if source.exists():
        depth=np.load(source)['depth_mm'];fig,axes=plt.subplots(2,6,figsize=(10,3.7));times=[0,10,20,30,40,49]
        for ep in range(2):
            for j,t in enumerate(times):
                ax=axes[ep,j];ax.imshow(depth[t,ep]/1000,cmap='gray_r',vmin=.2,vmax=1.5);ax.set_xticks([]);ax.set_yticks([])
                if ep==0:ax.set_title(f'Step {t}')
                if j==0:ax.set_ylabel(f'Episode {ep}')
        fig.suptitle('Rendered depth from fixed held-out episodes, seed 17');fig.tight_layout()
        fig.savefig(OUT/'depth_rollouts.pdf');fig.savefig(OUT/'depth_rollouts.png',dpi=200);plt.close(fig)


if __name__=='__main__':main()
