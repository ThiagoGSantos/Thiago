"""Write results/RELATORIO.md (Portuguese) and results/contract.json from the
JSON files run_research.py produced. Every criterion starts as FALHOU and
only turns PASSOU when the evidence file shows it (default-FAIL contract,
after anthropics/cwc-long-running-agents).

    python scripts/make_report.py --results results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else {}


def brl(x) -> str:
    if x is None or x != x:
        return "—"
    return f"R$ {x:,.0f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.0f}%"


def criteria(sym: str, r: Path) -> list[dict]:
    wf, br, goal, par = load(r / "walk_forward.json"), load(r / "breakdowns.json"), load(r / "goal.json"), load(r / "kandle_parity.json")
    oos, search = wf.get("oos", {}), wf.get("search", {})
    months = oos.get("months", {})
    years: dict[str, float] = {}
    for k, v in months.items():
        years[k[:4]] = years.get(k[:4], 0) + v
    gated = goal.get("risk_gated_oos", {})
    C = [
        ("Motores independentes concordam (Kandle = quantlab)", par.get("mismatched") == 0 and par.get("matched", 0) > 0
         and par.get("kandle_total_trades") == par.get("ours_total_trades"), "kandle_parity.json"),
        ("Walk-forward fora da amostra positivo depois dos custos", oos.get("total", 0) > 0, "walk_forward.json → oos.total"),
        ("Positivo em todos os anos fora da amostra", bool(years) and min(years.values()) > 0, "walk_forward.json → oos.months"),
        ("Sharpe deflacionado (DSR) >= 0,95 contando todas as variantes", (search.get("oos_dsr") or 0) >= 0.95, "walk_forward.json → search.oos_dsr"),
        ("Probabilidade de overfitting (PBO) <= 0,2", (search.get("pbo") or {}).get("pbo", 1) <= 0.2, "walk_forward.json → search.pbo"),
        ("Melhor que lado aleatório (p <= 0,05)", (br.get("random_direction_p") or 1) <= 0.05, "breakdowns.json → random_direction_p"),
        ("Média mensal >= R$ 5.000 com o controlador de risco ligado", (gated.get("avg_month") or 0) >= 5000, "goal.json → risk_gated_oos.avg_month"),
    ]
    return [{"simbolo": sym, "criterio": c, "status": "PASSOU" if ok else "FALHOU", "evidencia": ev} for c, ok, ev in C]


def section(sym: str, r: Path) -> str:
    q, pr, wf = load(r / "data_quality.json"), load(r / "prior_rules.json"), load(r / "walk_forward.json")
    br, fc, sy, ad, goal = load(r / "breakdowns.json"), load(r / "forecast.json"), load(r / "symbolic.json"), load(r / "adaptive.json"), load(r / "goal.json")
    L = [f"## {sym}", "", f"Dados: {q.get('rows', 0):,} barras, {q.get('days', 0)} pregões, {q.get('first', '')[:10]} a {q.get('last', '')[:10]}. "
         f"Saltos suspeitos sinalizados: {len(q.get('big_jumps', []))} ({', '.join(q.get('big_jumps', [])[:5])}).", ""]
    if pr:
        L += ["### Regras definidas antes desta rodada (sem nenhum ajuste)", "", "| Regra | Modo | Trades | Total | Por ano |", "|---|---|---:|---:|---|"]
        for name, res in pr.items():
            for mode, v in res.items():
                yrs = "; ".join(f"{y}: {brl(d['pnl'])}" for y, d in v["by_year"].items())
                L.append(f"| {name} | {mode} | {v['trades']} | {brl(v['total'])} | {yrs} |")
        L += ["", "Modo `worst` = stop vence empate no candle; `best` = alvo vence; `path` = caminho abertura→extremo próximo→outro→fechamento (igual ao Kandle). `slip1` = 1 tick de derrapagem por lado.", ""]
    if wf:
        o, s = wf.get("oos", {}), wf.get("search", {})
        L += ["### Seleção walk-forward (escolhe só com anos passados, opera o ano seguinte)", "", "| Ano testado | Variante escolhida | Resultado no ano |", "|---|---|---:|"]
        L += [f"| {p['test_year']} | {p['pick']} | {brl(p['test_total'])} |" for p in wf.get("picks", [])]
        L += ["", f"Fora da amostra: total {brl(o.get('total'))}, média mensal {brl(o.get('avg_month'))} (após IR {brl(o.get('avg_month_after_tax'))}), "
              f"meses positivos {pct(o.get('pct_months_positive'))}, pior mês {brl(o.get('worst_month'))}, rebaixamento máximo {brl(o.get('max_drawdown'))}.", "",
              f"Desconto pela busca: {s.get('n_variants')} variantes testadas; DSR {s.get('oos_dsr', float('nan')):.2f}; "
              f"PBO {((s.get('pbo') or {}).get('pbo', float('nan'))):.2f}; limite inferior RAS do melhor Sharpe diário {s.get('ras_best_lower_bound_daily', float('nan')):.3f} "
              f"({s.get('ras_n_positive', 0)} variantes com limite > 0); p do lado aleatório {br.get('random_direction_p')}.", ""]
    if br.get("by_hour_oos"):
        L += ["### Por horário de entrada (trades fora da amostra)", "", "| Hora | Trades | Total | Média |", "|---|---:|---:|---:|"]
        L += [f"| {h}h | {v['trades']} | {brl(v['total'])} | {brl(v['avg'])} |" for h, v in sorted(br["by_hour_oos"].items())]
        L.append("")
    if br.get("regime_oos"):
        g = br["regime_oos"]
        L += [f"Regime (HMM, só com dados até o pregão anterior): dias calmos {g['days_calm']} com média {brl(g['avg_pnl_calm'])}; "
              f"dias voláteis {g['days_volatile']} com média {brl(g['avg_pnl_volatile'])}.", ""]
    if fc:
        L += [f"Previsão probabilística (GBM de quantis + conformal adaptativo, decisão 30 min após a abertura): acerto de direção {pct(fc.get('direction_hit_rate'))}, "
              f"cobertura do intervalo {pct(fc.get('interval_coverage'))}; regra do intervalo {brl(fc.get('interval_rule', {}).get('total'))} em {fc.get('trades_interval_rule')} trades; "
              f"regra da mediana {brl(fc.get('median_rule', {}).get('total'))} em {fc.get('trades_median_rule')} trades.", ""]
    if sy:
        L += [f"Regressão simbólica (fórmula escolhida só no treino, testada no ano seguinte): total {brl(sy.get('oos', {}).get('total'))}. Fórmulas: "
              + "; ".join(f"{f['test_year']}: `{f['formula']}`" for f in sy.get("formulas", [])), ""]
    if ad:
        L += [f"Carteira adaptativa (Hedge com fixed-share sobre as 10 melhores do treino, pesos salvos em checkpoints/): total {brl(ad.get('oos', {}).get('total'))}, "
              f"média mensal {brl(ad.get('oos', {}).get('avg_month'))}.", ""]
    if goal:
        g = goal.get("risk_gated_oos", {})
        L += [f"Meta: com o controlador de risco ligado, média mensal {brl(g.get('avg_month'))} por unidade (1 contrato WIN / 2.500 ações PETR4). "
              f"Unidades para R$ 5.000/mês: {goal.get('units_for_goal') if goal.get('units_for_goal') else 'não se aplica (média ≤ 0)'}. "
              f"Bootstrap: chance de um mês ≥ R$ 5.000 com 1 unidade = {pct((goal.get('bootstrap_goal_at_1x') or {}).get('p_goal'))}.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    a = ap.parse_args()
    syms = [p.name for p in sorted(a.results.iterdir()) if p.is_dir() and (p / "walk_forward.json").exists()]
    crit = [c for s in syms for c in criteria(s, a.results / s)]
    (a.results / "contract.json").write_text(json.dumps(crit, indent=1, ensure_ascii=False))
    L = ["# Relatório de pesquisa WIN / PETR4 (somente paper trading)", "",
         "Tudo abaixo vem de `scripts/run_research.py` sobre o export de preços indicado em `data_inventory.json`. "
         "Nenhuma ordem real foi enviada; não há conexão com corretora no código.", "",
         "## Contrato (todo critério começa como FALHOU)", "", "| Símbolo | Critério | Status | Evidência |", "|---|---|---|---|"]
    L += [f"| {c['simbolo']} | {c['criterio']} | **{c['status']}** | `{c['evidencia']}` |" for c in crit]
    L.append("")
    L += [section(s, a.results / s) for s in syms]
    (a.results / "RELATORIO.md").write_text("\n".join(L))
    print(f"wrote {a.results / 'RELATORIO.md'}; {sum(c['status'] == 'PASSOU' for c in crit)}/{len(crit)} criteria passed")


if __name__ == "__main__":
    main()
