# POC DSPy local — Trade Surveillance e Insider Trading

POC didática, determinística e 100% local para demonstrar como DSPy pode estruturar a triagem e priorização de alertas de trade surveillance. Depois da instalação do pacote, não há chamadas de rede, APIs, chaves, modelos pagos ou downloads.

> **Limite obrigatório:** o rótulo `suspeita` significa apenas “priorizar para revisão humana”. A POC não acusa uma pessoa, não prova insider trading, não bloqueia operações e não produz decisão regulatória.

## Pergunta respondida

> É possível transformar a análise inicial de um alerta em um programa DSPy reproduzível, com contrato de entrada e saída, evidências padronizadas, métrica, compilação e comparação com rótulos históricos?

A POC responde que o mecanismo técnico é viável localmente. Ela não comprova eficácia em dados reais.

## Entrada

- operação realizada;
- data da operação;
- data do fato relevante;
- comportamento histórico;
- variação do ativo após a divulgação;
- relação do cliente com a companhia.

## Saída

```text
classificação: suspeita | nao_suspeita
prioridade: alta | media | baixa
justificativa: texto padronizado e não acusatório
evidências: lista de sinais objetivos
```

## Como funciona

1. `AvaliarAlertaTrade` declara o contrato DSPy tipado.
2. `TriagemTradeSurveillance` encapsula um `dspy.ChainOfThought`.
3. Treze casos sintéticos são divididos em oito para compilação e cinco para holdout.
4. `TradeSurveillanceDummyLM` deriva do `DummyLM` nativo.
5. Sem demos compiladas, o baseline é conservador.
6. `BootstrapFewShot` seleciona demonstrações usando `metrica_triagem`.
7. Com demos, o mock aplica uma política local, explícita e determinística.
8. O console compara baseline e programa compilado.

## Política sintética da POC

A pontuação local usa quatro famílias de sinais:

| Sinal | Pontos |
|---|---:|
| Operação até 30 dias antes do fato relevante | 2 |
| Movimento material favorável à direção da operação | 2 |
| Relação forte com a companhia | 2 |
| Relação indireta | 1 |
| Anomalia frente ao histórico | 1 |

- score `>= 6`: suspeita, prioridade alta;
- score `= 5`: suspeita, prioridade média;
- score `< 5`: não suspeita, prioridade baixa.

Esses pesos existem somente para tornar a POC auditável. Não representam regra da CVM, política real de corretora ou conclusão jurídica.

## Métricas implementadas

| Métrica | Interpretação na POC |
|---|---|
| Recall de casos confirmados | Percentual dos alertas sintéticos positivos recuperados |
| Taxa de falso positivo | Percentual dos negativos enviados indevidamente como suspeitos |
| Concordância com especialistas | Coincidência de classificação e prioridade com os rótulos sintéticos |
| Completude das evidências | Cobertura das famílias de sinais aplicáveis |
| Tempo de análise | Tempo médio local por alerta |

Não tire conclusão estatística a partir de cinco casos de holdout. O dataset pequeno serve para teste funcional.

## Execução

### PowerShell — Windows

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe trade_surveillance_poc.py
```

### Bash — Linux/macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python trade_surveillance_poc.py
```

A instalação do pacote é a única etapa que precisa de internet. A execução do script é totalmente local.

## Resultado esperado

O console deve mostrar:

- zero demos no programa original e demos no compilado;
- recall do baseline igual a `0%`;
- recall compilado igual a `100%`;
- falso positivo compilado igual a `0%`;
- concordância e completude compiladas iguais a `100%`;
- `AUTOTESTE: OK`.

Esses números são deliberadamente controlados pelo mock e **não são benchmark de produção**.

## O que levar para um piloto real

1. Definir com Compliance o que constitui alerta positivo e prioridade.
2. Remover identificadores e usar controles de acesso adequados.
3. Separar treino, validação, teste temporal e conjunto “golden”.
4. Comparar DSPy com o baseline atual usando dados revisados.
5. Medir recall por tipologia, falso positivo, calibração, latência e custo.
6. Exigir evidências rastreáveis e abstenção quando faltarem dados.
7. Manter analista humano como responsável pela investigação e decisão.
8. Registrar versões de dados, modelo, métrica, política e programa compilado.

## Onde DSPy ajuda

- estruturar classificação e priorização;
- selecionar demonstrações;
- padronizar justificativas e evidências;
- comparar com rótulos históricos;
- recompilar quando dados, modelo ou política mudarem;
- executar regressões orientadas por métricas.

## Onde não usar

- decisão autônoma de acusar, bloquear ou reportar uma pessoa;
- substituição de regras legais ou controles determinísticos;
- dados reais sem segurança, base legal e governança;
- produção sem validação temporal, revisão independente e monitoramento;
- casos nos quais não exista métrica confiável ou rótulo revisado.
