"""Sinh bảng LaTeX và macro số liệu cho báo cáo trực tiếp từ kết quả trong outputs/, để số trong báo cáo luôn khớp với mã.

Chạy sau ``run_all.py``:
    python tools/make_tables.py           # đọc outputs/        → ghi report/generated/
    python tools/make_tables.py --quick   # đọc outputs/quick/  → ghi report/generated_quick/ (chỉ để xem thử)

Trong báo cáo: ``\\input{generated/macros}`` một lần ở phần mở đầu, rồi ``\\input{generated/tab_step13}`` ở chỗ cần bảng,
hoặc dùng macro trong câu văn, ví dụ ``PR-AUC sau drift là \\LatePrAucFull``. Bảng dùng gói ``booktabs``.
Bước nào chưa chạy thì bảng của bước đó được bỏ qua (có thông báo).
"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def num(v, d=3):
    """Số kiểu Việt Nam: dấu phẩy thập phân, NaN thành gạch ngang."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '--'
    if isinstance(v, float) and v.is_integer() and abs(v) >= 2:       # cột đếm đọc từ CSV thành float
        v = int(v)
    if isinstance(v, int) and not isinstance(v, bool):
        return f'{v:,}'.replace(',', '.')
    return f'{v:.{d}f}'.replace('.', '{,}')


def tex_escape(s):
    return re.sub(r'([%&#_])', r'\\\1', str(s))


def table(df, caption, label, digits=3, index_name=''):
    cols = list(df.columns)
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\begin{tabular}{l' + 'r' * len(cols) + '}', r'\toprule',
             ' & '.join([tex_escape(index_name)] + [tex_escape(c) for c in cols]) + r' \\', r'\midrule']
    for idx, row in df.iterrows():
        cells = [num(v, digits) if isinstance(v, (int, float)) else tex_escape(v) for v in row]
        lines.append(' & '.join([tex_escape(idx)] + cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\end{table}', '']
    return '\n'.join(lines)


def macro(name, value, d=3):
    return rf'\newcommand{{\{name}}}{{{num(value, d) if isinstance(value, (int, float)) else value}}}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    out = ROOT / 'outputs' / ('quick' if args.quick else '')
    gen = ROOT / 'report' / ('generated_quick' if args.quick else 'generated')
    gen.mkdir(parents=True, exist_ok=True)
    macros, written = ['% Sinh tự động bởi tools/make_tables.py — không sửa tay.'], []

    def save(name, text):
        (gen / f'{name}.tex').write_text('% Sinh tự động bởi tools/make_tables.py — không sửa tay.\n' + text, encoding='utf-8')
        written.append(name)

    def have(*files):
        miss = [f for f in files if not (out / f).exists()]
        if miss:
            print('Bỏ qua (chưa có):', ', '.join(miss))
        return not miss

    # Bước 10: bảng tổng hợp cuối cùng
    if have('step10_metrics_by_period.csv'):
        R = pd.read_csv(out / 'step10_metrics_by_period.csv')
        g = R.groupby(['Mô hình', 'Giai đoạn'], sort=False)[['f1', 'pr_auc', 'recall@5%']].mean().unstack('Giai đoạn')
        t = pd.DataFrame({'F1 toàn bộ': g[('f1', 'Toàn bộ (35–49)')], 'F1 trước drift': g[('f1', 'Trước drift (35–42)')],
                          'F1 sau drift': g[('f1', 'Sau drift (43–49)')], 'PR-AUC sau drift': g[('pr_auc', 'Sau drift (43–49)')],
                          'Recall@5% sau drift': g[('recall@5%', 'Sau drift (43–49)')]})
        save('tab_step10', table(t, 'Kết quả trên test theo giai đoạn (trung bình các seed).', 'tab:gen-step10', index_name='Mô hình'))
        for key, name in [('XGB (tĩnh)', 'Static'), ('XGB online (d = 1)', 'Online')]:
            if key in t.index:
                macros += [macro(f'FOneAll{name}', t.loc[key, 'F1 toàn bộ']), macro(f'FOneLate{name}', t.loc[key, 'F1 sau drift']),
                           macro(f'PrAucLate{name}', t.loc[key, 'PR-AUC sau drift'])]

    # Bước 12: label shift
    if have('step12_results.csv', 'step12_summary.json'):
        R = pd.read_csv(out / 'step12_results.csv')
        g = R[R.model == 'XGB'].groupby(['Cách', 'giai đoạn'], sort=False).f1.mean().unstack('giai đoạn')
        save('tab_step12', table(g, 'Bước 12: F1 của XGB khi hiệu chỉnh xác suất và chỉnh theo tỉ lệ illicit ước lượng bằng EM.',
                                 'tab:gen-step12', index_name='Cách'))
        S = json.loads((out / 'step12_summary.json').read_text())
        macros.append(macro('EmAdopted', 'có' if S['adopt_em_by_dev_rule']['XGB'] else 'không'))

    # Bước 13: học chủ động
    if have('step13_summary_table.csv', 'step13_summary.json'):
        t = pd.read_csv(out / 'step13_summary_table.csv', index_col=0)
        save('tab_step13', table(t, 'Bước 13: ngân sách điều tra mỗi step, chiến lược chọn trên dev và PR-AUC sau drift trên test.',
                                 'tab:gen-step13', index_name='Ngân sách'))
        S = json.loads((out / 'step13_summary.json').read_text())
        macros += [macro('LatePrAucNoUpdate', S['late_pr_auc_static']), macro('LatePrAucFull', S['late_pr_auc_full_labels'])]
        words = {2: 'Two', 5: 'Five', 10: 'Ten', 20: 'Twenty'}          # tên macro LaTeX không được chứa chữ số
        for f, v in S['late_pr_auc_chosen'].items():
            pct = int(round(float(f) * 100))
            if pct in words:
                macros.append(macro(f'LatePrAucBudget{words[pct]}', v))   # ví dụ \LatePrAucBudgetFive

    # Bước 14: SHAP
    if have('step14_summary.json', 'step14_explanation_shift.csv'):
        S = json.loads((out / 'step14_summary.json').read_text())
        sh = pd.read_csv(out / 'step14_explanation_shift.csv', index_col=0)
        save('tab_step14_shift', table(sh, 'Bước 14: AUC phân biệt step 35--42 với 43--49 bằng vector SHAP và bằng đặc trưng thô.',
                                       'tab:gen-step14', index_name='Lớp'))
        d = pd.DataFrame({'Δ φ (sau − trước drift)': S['top_negative_shift_after_drift']})
        save('tab_step14_delta', table(d, 'Bước 14: đặc trưng kéo giao dịch illicit sau drift về phía licit mạnh nhất.',
                                       'tab:gen-step14-delta', index_name='Đặc trưng'))
        m = S['mean_margin_illicit']
        macros += [macro('MarginIllicitBefore', m['Test trước drift (35–42)'], 1), macro('MarginIllicitAfter', m['Test sau drift (43–49)'], 1),
                   macro('ShiftAucIllicit', sh.loc['Illicit', 'AUC trên vector SHAP']), macro('ShiftAucLicit', sh.loc['Licit', 'AUC trên vector SHAP'])]

    # Bước 15: tinh chỉnh siêu tham số
    if have('step15_summary.json'):
        S = json.loads((out / 'step15_summary.json').read_text())
        rows = {}
        for k, dev in S['dev_pr_auc'].items():
            te = S['test'][k]
            rows[k] = {'PR-AUC dev': dev, 'F1 test': te['Test (35–49)']['f1'], 'F1 trước drift': te['Test đầu (35–42)']['f1'],
                       'PR-AUC sau drift': te['Test cuối (43–49)']['pr_auc']}
        save('tab_step15', table(pd.DataFrame(rows).T, 'Bước 15: cấu hình mặc định và cấu hình Optuna (5 seed; test chỉ để báo cáo).',
                                 'tab:gen-step15', index_name='Mô hình – cấu hình'))
        macros += [macro(f'TunedAdopted{m.capitalize()}', 'có' if v else 'không') for m, v in S['adopt'].items()]   # \TunedAdoptedXgb

    words = {2: 'Two', 5: 'Five', 10: 'Ten'}
    def count(v):                                                     # cột đếm (trung bình seed): số nguyên hoặc 1 chữ số lẻ; thiếu thì gạch ngang
        return '--' if pd.isna(v) else str(int(v)) if float(v).is_integer() else num(float(v), 1)

    # Bước 16: học chủ động thích nghi
    if have('step16_summary_table.csv', 'step16_summary.json'):
        t = pd.read_csv(out / 'step16_summary_table.csv')
        t.index = t['Ngân sách'] + ' · ' + t['Cách']
        t = t.drop(columns=['Ngân sách', 'Cách'])
        t['GD illicit tìm được (test)'] = t['GD illicit tìm được (test)'].map(count)
        save('tab_step16', table(t, 'Bước 16: trộn 80/20 và đổi sang "Bất định" khi bộ giám sát báo động, so với các chiến lược của bước 13.',
                                 'tab:gen-step16', index_name='Ngân sách · cách'))
        S = json.loads((out / 'step16_summary.json').read_text())
        for pct, w in words.items():
            for name, key in [('Switch', 'Đổi khi báo động'), ('Mix', 'Trộn 80/20')]:
                if f'{key} · {pct}%' in S['late_pr_auc']:
                    macros.append(macro(f'LatePrAuc{name}{w}', S['late_pr_auc'][f'{key} · {pct}%']))   # \LatePrAucSwitchFive

    # Bước 17: conformal / ACI
    if have('step17_summary.json'):
        S = json.loads((out / 'step17_summary.json').read_text())
        rows = {k: {'Recall test': v['Test (35–49)']['recall'], '% cảnh báo test': v['Test (35–49)']['tỉ lệ cảnh báo (%)'],
                    'Recall sau drift': v['Test cuối (43–49)']['recall'], '% cảnh báo sau drift': v['Test cuối (43–49)']['tỉ lệ cảnh báo (%)'],
                    'Precision sau drift': v['Test cuối (43–49)']['precision'], 'Recall TB theo step': S['step_recall_mean'][k]}
                for k, v in S['test'].items()}
        save('tab_step17', table(pd.DataFrame(rows).T, 'Bước 17: các cách đặt ngưỡng với mục tiêu recall 90\\% (\\% cảnh báo = phần trăm giao dịch bị gắn cờ).',
                                 'tab:gen-step17', digits=3, index_name='Dòng điểm số · cách'))
        for stream, name in [('XGB tĩnh', 'Static'), ('XGB online (d = 1)', 'Online')]:
            late = S['test'][f'{stream} · ACI']['Test cuối (43–49)']
            macros += [macro(f'AciRecallLate{name}', late['recall']), macro(f'AciAlertLate{name}', late['tỉ lệ cảnh báo (%)'], 1)]

    # Bước 18: chính sách huấn luyện lại
    if have('step18_summary_table.csv'):
        t = pd.read_csv(out / 'step18_summary_table.csv', index_col=0)
        t = t[['Số lần huấn luyện lại (15–49)', 'Độ trễ phản ứng (step)', 'PR-AUC Dev (20–34)', 'PR-AUC Test cuối (43–49)', 'F1 Test (35–49)']]
        late = t['PR-AUC Test cuối (43–49)'].copy()
        n_re = t['Số lần huấn luyện lại (15–49)'].copy()
        for c in ['Số lần huấn luyện lại (15–49)', 'Độ trễ phản ứng (step)']:
            t[c] = t[c].map(count)
        save('tab_step18', table(t, 'Bước 18: số lần huấn luyện lại và hiệu năng của từng chính sách (trung bình các seed).',
                                 'tab:gen-step18', index_name='Chính sách'))
        for key, name in [('Mỗi step', 'EveryStep'), ('Định kỳ 3', 'PeriodicThree'), ('CBPE + dồn 5', 'CbpeBurst'),
                          ('Định kỳ 3 + CBPE dồn 5', 'HybridCbpeThree'), ('Định kỳ 5 + CBPE dồn 5', 'HybridCbpeFive')]:
            if key in t.index:
                macros += [macro(f'RetrainLate{name}', late[key]), macro(f'RetrainCount{name}', float(n_re[key]), 1)]

    # ------------------------------------------------------------------ phần GNN (bước 19–23)
    def sci(v):                                                       # số rất nhỏ: dạng a,b·10^k trong chế độ toán
        if v is None or v == 0:
            return '0'
        e = int(math.floor(math.log10(abs(v))))
        return f'${v / 10 ** e:.1f}'.replace('.', '{,}') + rf'\cdot 10^{{{e}}}$'

    yes_no = lambda b: 'có' if b else 'không'
    PER = {'Test (35–49)': 'test', 'Test đầu (35–42)': 'trước drift', 'Test cuối (43–49)': 'sau drift'}

    # Bước 19: cấu trúc đồ thị
    if have('step19_summary.json'):
        S = json.loads((out / 'step19_summary.json').read_text())
        cols = ['đồng loại cạnh', 'đồng loại của illicit', '% illicit có ≥ 1 hàng xóm illicit', 'illicit: % hàng xóm licit',
                'illicit: % hàng xóm không nhãn', 'licit: % hàng xóm có nhãn cùng lớp']
        t = pd.DataFrame(S['by_period']).T[cols].astype(float)
        save('tab_step19', table(t, 'Bước 19: mức đồng loại của đồ thị giao dịch theo giai đoạn (hàng xóm vô hướng).', 'tab:gen-step19',
                                 index_name='Giai đoạn'))
        bp = S['by_period']
        macros += [macro('CrossStepEdges', S['cross_step_edges']),
                   macro('IllicitHomTrain', bp['Train (1–34)']['đồng loại của illicit'], 2),
                   macro('IllicitHomEarly', bp['Test trước drift (35–42)']['đồng loại của illicit'], 2),
                   macro('IllicitHomLate', bp['Test sau drift (43–49)']['đồng loại của illicit'], 2)]

    # Bước 20: so sánh GNN
    if have('step20_summary.json'):
        S = json.loads((out / 'step20_summary.json').read_text())
        rows = {}
        for k, v in S['table'].items():
            fs, var, m = k.split(' · ')
            rows[f'{m} · {fs}' + (' · cạnh xáo trộn' if var == 'xáo trộn' else '')] = {
                'PR-AUC dev': v['PR-AUC dev'], 'PR-AUC trước drift': v['PR-AUC Test đầu (35–42)'],
                'PR-AUC sau drift': v['PR-AUC Test cuối (43–49)'], 'F1 test': v['F1 Test (35–49)']}
        save('tab_step20', table(pd.DataFrame(rows).T, 'Bước 20: GNN, MLP và XGB theo cùng giao thức (trung bình 5 seed; ngưỡng F1 chọn trên dev).',
                                 'tab:gen-step20', index_name='Mô hình · đặc trưng'))
        macros += [macro('GnnBestDev', S['best_gnn_dev']), macro('GnnGapDevXgb', S['gap_dev_vs_xgb']),
                   macro('LeakMaxDiff', sci(max(S['leak_max_diff'].values())))]

    # Bước 21: độ sâu và oversmoothing
    if have('step21_summary.json'):
        S = json.loads((out / 'step21_summary.json').read_text())
        t = pd.DataFrame(S['table']).T
        t['Năng lượng Dirichlet (logit)'] = t['Năng lượng Dirichlet (logit)'].map(sci)
        t = t[['PR-AUC val', 'Năng lượng Dirichlet (logit)', 'Độ tách illicit–licit']]
        save('tab_step21', table(t, 'Bước 21: PR-AUC val, năng lượng Dirichlet của logit và độ tách hai lớp theo độ sâu (3 fold dev, 3 seed).',
                                 'tab:gen-step21', index_name='Mô hình · độ sâu'))

    # Bước 22: GNN trong vòng lặp cập nhật
    if have('step22_summary.json'):
        S = json.loads((out / 'step22_summary.json').read_text())
        metric = {'pr_auc': 'PR-AUC', 'f1': 'F1'}
        rows = {n: {f'{metric[c]} {PER[p]}': v[f'{p} · {c}'] for p in ['Test đầu (35–42)', 'Test cuối (43–49)'] for c in metric}
                for n, v in S['table'].items()}
        save('tab_step22', table(pd.DataFrame(rows).T, 'Bước 22: huấn luyện lại mỗi step (d = 1) và thích nghi không cần nhãn kiểu Matcha.',
                                 'tab:gen-step22', index_name='Cách'))
        late = {n: v['Test cuối (43–49) · pr_auc'] for n, v in S['table'].items()}
        for m, name in [('XGB', 'Xgb'), ('MLP', 'Mlp'), ('SAGE', 'Sage'), ('GPR', 'Gpr')]:
            if f'{m} online' in late:
                macros.append(macro(f'OnlineLate{name}', late[f'{m} online']))
        macros += [macro('TtaAdopted', yes_no(S['tta_adopted'])), macro('TtaBestLr', S['tta_best_lr'])]

    # Bước 23: hybrid và conformal khuếch tán
    if have('step23_summary.json'):
        S = json.loads((out / 'step23_summary.json').read_text())
        h = pd.DataFrame(S['hybrid']).T[['PR-AUC dev', 'PR-AUC Test đầu (35–42)', 'PR-AUC Test cuối (43–49)', 'F1 Test (35–49)']]
        h.columns = ['PR-AUC dev', 'PR-AUC trước drift', 'PR-AUC sau drift', 'F1 test']
        save('tab_step23_hybrid', table(h, 'Bước 23A: XGB thêm đặc trưng gộp hàng xóm theo lớp dự đoán (dự đoán tầng 1 ngoài fold theo step).',
                                        'tab:gen-step23-hybrid', index_name='Cách'))
        rows = {k.replace('λ=', 'λ = '): {f'Recall {PER[p]}': v[f'{p} · recall'] for p in ['Test đầu (35–42)', 'Test cuối (43–49)']}
                | {f'% cảnh báo {PER[p]}': v[f'{p} · tỉ lệ cảnh báo (%)'] for p in ['Test đầu (35–42)', 'Test cuối (43–49)']}
                for k, v in S['conformal'].items()}
        save('tab_step23_conformal', table(pd.DataFrame(rows).T, 'Bước 23B: ACI với điểm khuếch tán DAPS, mục tiêu recall 90\\%.',
                                           'tab:gen-step23-conformal', index_name='Dòng điểm · λ'))
        macros += [macro('HybridGainDev', S['hybrid_gain_dev']), macro('HybridAdopted', yes_no(S['hybrid_adopted']))]
        for stream, name in [('XGB online', 'Xgb'), ('SAGE online', 'Sage')]:
            if stream in S['lambda_selected']:
                macros.append(macro(f'DapsLambda{name}', S['lambda_selected'][stream], 2))

    (gen / 'macros.tex').write_text('\n'.join(macros) + '\n', encoding='utf-8')
    print(f'Đã ghi {len(written)} bảng + macros.tex vào {gen.relative_to(ROOT)}: {written}')


if __name__ == '__main__':
    main()
