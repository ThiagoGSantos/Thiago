# trading-lab

Laboratório de pesquisa para WIN e PETR4. **Somente paper trading**: não existe
conexão com corretora no código, e `quantlab/risk.py` se recusa a rodar se
alguém pedir modo real.

## Como rodar (com o seu export do Profit)

1. Deixe o export original onde está e não mexa nele. Nesta sessão ele fica em
   `/home/user/dados_originais/Precos_WIN_PETR4`, somente leitura. O roteiro só lê
   esse diretório e se recusa a gravar dentro dele.
2. Rode a pesquisa. Cópias e caches vão para outra pasta (`--work`):

```bash
python scripts/run_research.py --data /home/user/dados_originais/Precos_WIN_PETR4 --work /home/user/trabalho --out results
```

   No início e no fim, o roteiro grava o SHA-256 de cada arquivo original
   (`results/data_inventory.json`) e para com erro se algum mudou.

3. Gere o relatório:

```bash
python scripts/make_report.py --results results
```

O relatório fica em `results/RELATORIO.md`. Cada critério do contrato começa
como FALHOU e só passa com a evidência apontada.

## O que tem aqui

| Pasta / arquivo | Para quê |
|---|---|
| `quantlab/data.py` | lê o CSV do Profit (`;` e vírgula decimal), limpa e sinaliza saltos |
| `quantlab/costs.py`, `config/costs.toml` | custos da B3 (taxa da PETR4 muda em 04/01/2027), slippage, IR |
| `quantlab/engine.py` | motor barra a barra: modos `worst`, `best` e `path` (igual ao Kandle) |
| `quantlab/risk.py`, `config/risk.toml` | controlador de risco independente: limites diário e mensal, kill switch, auditoria |
| `quantlab/strategies.py` | ORB, regra 0,52, noise-area, UT Bot, reversão à VWAP, reteste da abertura (b3-quant-lab 006) |
| `quantlab/regimes.py` | HMM com probabilidades filtradas (sem olhar o futuro) |
| `quantlab/forecast.py` | previsão por quantis + conformal adaptativo |
| `quantlab/symreg.py` | regressão simbólica por programação genética |
| `quantlab/adaptive.py` | carteira adaptativa (Hedge fixed-share) com estado salvo em `checkpoints/` |
| `quantlab/validate.py` | PSR, DSR, RAS, PBO, teste de lado aleatório, bootstrap da meta mensal |
| `quantlab/kandle.py` | ponte com o Kandle (segundo motor, independente) |
| `scripts/scan_bots.py` | catálogo das regras usadas nos repositórios de bots |

## Fontes das ideias (reimplementadas, não copiadas)

- ML4T 3ª ed. (stefan-jansen/machine-learning-for-trading): DSR/PSR, CSCV, conformal adaptativo, HMM filtrado.
- RSv618/rademacher-anti-serum: limite RAS.
- Kernel-Hunter/kandle (MIT): segundo motor de backtest e gráficos com import de CSV.
- summersongoncalves/b3-quant-lab: hipótese 006 (reteste da abertura) e custos de referência do WIN.
- Jakeschincariol/day-trader-skill: checagem de risco ordem a ordem; convenção stop antes do alvo.
- anthropics/cwc-long-running-agents: contrato que começa em FALHOU e passagem de turno.
