# Passagem de turno

Atualizado: 2026-12-27.

## Feito
- Motor, custos, risco, estratégias, regimes, previsão, regressão simbólica, adaptativo, validação: 31 testes passam.
- Paridade com o Kandle: mesmos trades nos dois motores (teste sintético e checagem de período inteiro).
- Catálogo de 201 repositórios de bots (`results/bot_catalog.csv`, `results/bot_families.json`).
- Pipeline completo testado ponta a ponta em dados SINTÉTICOS (só para checar o código; números descartados).

## Bloqueado
- Falta o export real (`Precos_WIN_PETR4`). Sem ele não há resultado de pesquisa.
- Cota diária do conector TradingView esgotada em 2026-12-27.

## Próximo passo
1. Extrair o export em `/home/user/dados_originais/` (somente leitura) e rodar `scripts/run_research.py --data <essa pasta> --work /home/user/trabalho`, depois `scripts/make_report.py`.
2. Conferir os dias sinalizados em `data_quality.json` (saltos) antes de confiar nos números.
3. Testar a hipótese 006 em 2020-2022, período que o b3-quant-lab nunca viu.

## Cuidado
- O export original nunca é alterado: o roteiro confere o SHA-256 de todos os arquivos antes e depois.
- Kandle exporta só os últimos 500 trades; o período inteiro é conferido pelo resumo dele.
- No script do Kandle, `dayofmonth[1]` disparou "novo dia" errado às 10:15; o script usa uma chave de data guardada em `var`.
- Taxa por contrato do WIN não está verificada (R$ 0,25–0,30 por lado); o roteiro varre a sensibilidade.
