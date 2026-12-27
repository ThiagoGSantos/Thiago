# Passagem de turno

Atualizado: 2026-12-27.

## Feito
- Motor, custos, risco, estratégias, regimes, previsão, regressão simbólica, adaptativo, validação: 31 testes passam.
- Paridade com o Kandle: mesmos trades nos dois motores (teste sintético e checagem de período inteiro).
- Catálogo de 201 repositórios de bots por PALAVRA-CHAVE; as regras de cada bot ainda não foram extraídas nem testadas (`results/bot_catalog.csv`, `results/bot_families.json`).
- Pipeline completo testado ponta a ponta em dados SINTÉTICOS (só para checar o código; números descartados).

## Bloqueado
- Falta o export real (`Precos_WIN_PETR4`). Sem ele não há resultado de pesquisa.
- Cota diária do conector TradingView esgotada em 2026-12-27.

## Próximo passo
1. Extrair o export em `/home/user/dados_originais/` (somente leitura) e rodar `scripts/run_research.py --data <essa pasta> --work /home/user/trabalho`, depois `scripts/make_report.py`.
2. Conferir os dias sinalizados em `data_quality.json` (saltos) antes de confiar nos números.
3. Testar a mistura das 4 estratégias promissoras do b3-quant-lab (ORB, momentum_intradiario, reteste_abertura,
   direcao_do_dia) em 08/2020-06/2023 e 02/2026-12/2026, períodos fora dos relatórios deles.
   Resultado publicado, 07/2023-02/2026: `results/mistura_b3ql.txt` (R$ 36/dia com 1 contrato de cada, DSR 0,81).

## Cuidado
- 3 dos 237 repositórios não clonaram, entre eles jarbasdacosta/safecluster (o GitHub pede login).
- O export original nunca é alterado: o roteiro confere o SHA-256 de todos os arquivos antes e depois.
- Kandle exporta só os últimos 500 trades; o período inteiro é conferido pelo resumo dele.
- No script do Kandle, `dayofmonth[1]` disparou "novo dia" errado às 10:15; o script usa uma chave de data guardada em `var`.
- Taxa por contrato do WIN não está verificada (R$ 0,25–0,30 por lado); o roteiro varre a sensibilidade.
