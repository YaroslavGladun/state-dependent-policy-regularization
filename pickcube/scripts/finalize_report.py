"""Add descriptive interpretation and packaging metadata after the final audit.

Does not change frozen analyses, metrics, training, or evaluation. Run after
scripts/summarize.py and scripts/audit_results.py. All added interpretation is
post-experiment and descriptive; no significance or superiority claim is made.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports'


def main():
    results = json.loads((OUT/'results.json').read_text())
    audit = json.loads((OUT/'final_audit.json').read_text())
    status = json.loads((OUT/'status.json').read_text())
    assert audit['passed'] and status['state'] == 'complete'
    groups = {(x['policy'], x['condition']): x for x in results['aggregate']}
    hours = sum(x['wall_seconds'] for x in status['records'])/3600
    old_hours = results['technical_repeat']['old_series_compute']['process_wall_seconds']/3600
    paragraphs = [
        'Завершено всі 101 завдання: 27 основних навчань і 72 тестові оцінювання, '
        '36 864 епізоди, по три training seed у кожній із 24 груп. Сирі лічильники, '
        'хеші checkpoints, бюджети, порядок навчання перед тестуванням і початкові '
        'стани перевірено незалежним скриптом `scripts/audit_results.py`. '
        'Максимальна розбіжність початкових станів — 9.425×10⁻⁷ за допуску 10⁻⁵.',
        'PPO перед фінальною depth-дистиляцією підвищує середній success_once '
        'з 65.6% до 75.7%. Різниці для seed 17, 29 і 43 становлять відповідно '
        '+15.04, +10.35 і +4.88 відсоткового пункту; середня різниця +10.09 в.п., '
        'SD між seed 5.08 в.п. Це позитивний описовий результат у трьох повторах, '
        'але він не встановлює статистичної значущості чи переносимості на інші задачі.',
        'Пряме depth BC на спільному корпусі демонстрацій досягає 96.2% ± 0.5 в.п. '
        'проти 75.7% ± 6.2 в.п. у фінального depth DAgger після PPO. Отже, перевага '
        'повного ланцюжка над простішим зоровим контролером на цьому бенчмарку '
        'не підтвердилася. Успіх наприкінці епізоду в цих двох моделей становить '
        '92.3% і 57.2% відповідно; успіх хоча б одного разу не означає стале утримання.',
        'Навчання depth student із відвідуванням власних станів (DAgger) дає '
        '75.7%, а BC лише на траєкторіях PPO-вчителя — 16.3%, за однакових '
        '819 200 міток і 16 000 оновлень. Середня парна різниця +59.44 в.п. '
        'Порівняння стосується цих двох режимів фінальної дистиляції; пряме '
        'source depth BC використовує інший корпус і бюджет навчання.',
        'PPO з прив’язкою до вчителя має 99.8% успіхів; без прив’язки і з нуля — '
        'по 99.0% у середньому. Warm-start без прив’язки не має переваги над '
        'scratch за фінальним success_once при 5.12 млн додаткових RL-кроків. '
        'Криві development показують швидший ранній прогрес warm-start, але його '
        'попереднє навчання потребує додаткових ресурсів. Різницю +0.85 в.п. '
        'для anchor слід розглядати як малу описову різницю трьох повторів.',
        'Шум глибини 5 мм знижує середній success_once фінального depth DAgger '
        'з 75.7% до 72.1%. Комбінація шуму 10 мм і 5% пропущених пікселів '
        'знижує успіх усіх зорових моделей до 0–0.2%; приховування всієї глибини '
        'також дає близько нуля. Це свідчить про залежність від глибини та '
        'слабку стійкість до перевіреної комбінованої корупції. Окремий внесок '
        'шуму 10 мм і пропусків цією серією не розділено.',
        'Для статті ці результати підтримують аналіз внеску PPO і режиму '
        'дистиляції та показують втрату якості під час перенесення state teacher '
        'у depth student. Вони не підтримують твердження про загальну перевагу '
        'повного алгоритмічного ланцюжка. Досліджено одну номінальну симуляційну '
        'задачу, три повтори зі спільним експертом і корпусом, без перенесення '
        'між геометріями, curriculum, DPPO чи реальними роботами.',
    ]
    current_env_steps = sum(x['env_steps'] for x in results['costs'] if x['run'].startswith('runs/seed_'))
    assert current_env_steps == 55296000
    cost = {
        'primary_training_env_steps': current_env_steps,
        'source_generation_env_steps': results['demonstration_generation_env_steps'],
        'test_env_steps': audit['test_episodes_verified']*50,
        'source_bc_and_dit_updates_across_three_seeds': 300000,
        'auxiliary_source_training_env_steps_not_repeated': 11929600,
        'current_101_jobs_process_wall_hours': hours,
        'superseded_101_jobs_process_wall_hours': old_hours,
        'scope': 'Job wall time includes preparation, training, development checks and testing; it is not GPU-kernel time. Prior preparatory pilots have additional cost.',
    }
    costs_text = (
        f'Основна виправлена серія потребувала {current_env_steps:,} взаємодій для '
        f'навчання, {cost["source_generation_env_steps"]:,} для генерації демонстрацій '
        f'і {cost["test_env_steps"]:,} для тестування. Окремо source BC та DiT '
        'виконали загалом 300 000 offline-оновлень у трьох seed. Спільний допоміжний '
        'експерт раніше використав 11 929 600 взаємодій і не перенавчався для повтору. '
        f'Сума часу процесів 101 завдання — {hours:.2f} год; попередньої збереженої '
        f'серії — ще {old_hours:.2f} год. Це час процесів, а не точний час GPU-ядер; '
        'додаткові підготовчі пілоти збережено окремо. Однаковий додатковий '
        'RL-бюджет не означає однакову сумарну вартість методів.'
    )
    (OUT/'interpretation_uk.json').write_text(json.dumps({
        'scope': 'Post-experiment descriptive interpretation of corrected protocol 1.2 only',
        'paragraphs': paragraphs, 'costs': cost,
        'visual_qa': ['nominal_success', 'ppo_learning', 'depth_learning', 'depth_rollouts'],
        'figure_notes': 'Bars/curves show means; error bars/bands are between-seed SD, not confidence intervals. Learning curves use development episodes. Depth frames are fixed seed17 episodes0,1, not selected for success.',
    }, ensure_ascii=False, indent=2)+'\n')
    report = (OUT/'SUMMARY_UK.md').read_text()
    marker = '\n## Інтерпретація завершеної серії\n'
    report = report.split(marker)[0].rstrip()
    report += marker+'\n'+'\n\n'.join(paragraphs)+'\n\n## Обчислювальні витрати\n\n'+costs_text+'\n'
    report += '\n## Позначення на графіках\n\nСтовпчики й лінії показують середні, '
    report += 'похибки й затінення — SD між трьома seed, а не довірчі інтервали. '
    report += 'Криві навчання побудовано за development-епізодами. '
    report += 'Кадри глибини походять із фіксованих тестових епізодів 0 і 1 для seed 17.\n'
    (OUT/'SUMMARY_UK.md').write_text(report)
    policies = ['dit', 'direct_bc', 'depth_dagger', 'depth_bc', 'depth_no_ppo']
    labels = ['Depth DiT', 'Direct depth BC', 'Depth DAgger\nafter PPO',
              'Depth BC\nafter PPO', 'Depth DAgger\nwithout PPO']
    conditions = ['clean', 'noise5', 'noise10_dropout5', 'blank']
    legends = ['Clean', '5 mm noise', '10 mm noise + 5% dropout', 'Blank depth']
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(policies))
    for i, (condition, legend, color) in enumerate(zip(conditions, legends, ['#4477aa', '#66ccee', '#ee6677', '#999999'])):
        means = [100*groups[p, condition]['success_once_rate_mean'] for p in policies]
        sds = [100*groups[p, condition]['success_once_rate_sd'] for p in policies]
        ax.bar(x+(i-1.5)*.19, means, width=.18, yerr=sds, capsize=2, color=color, label=legend)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Test success within 50 steps (%)')
    ax.set_ylim(0, 108)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.24), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT/'sensor_robustness.png', dpi=180)
    fig.savefig(OUT/'sensor_robustness.pdf')
    plt.close(fig)
    print(json.dumps(cost, indent=2))


if __name__ == '__main__':
    main()
