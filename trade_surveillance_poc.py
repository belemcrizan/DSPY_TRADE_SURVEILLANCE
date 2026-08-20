
from __future__ import annotations

import os
import random
import re
import statistics
import time
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

# Mantem o cache dentro da pasta local e evita dependencias de permissoes globais.
os.environ.setdefault("DSPY_CACHEDIR", str(Path(__file__).parent / ".dspy_cache"))

import dspy
from dspy.utils import DummyLM


Classificacao = Literal["suspeita", "nao_suspeita"]
Prioridade = Literal["alta", "media", "baixa"]


class AvaliarAlertaTrade(dspy.Signature):
    """Faça somente triagem de risco e priorização para revisão humana."""

    operacao_realizada: str = dspy.InputField(
        desc="Tipo, quantidade, preço e ativo da operação"
    )
    data_operacao: str = dspy.InputField(desc="Data ISO YYYY-MM-DD da operação")
    data_fato_relevante: str = dspy.InputField(
        desc="Data ISO YYYY-MM-DD da divulgação pública"
    )
    comportamento_historico: str = dspy.InputField(
        desc="Comparação da operação com o padrão histórico do cliente"
    )
    variacao_ativo_pct: float = dspy.InputField(
        desc="Variação percentual do ativo após a divulgação"
    )
    relacao_cliente_companhia: str = dspy.InputField(
        desc="Relação conhecida entre cliente e companhia"
    )

    classificacao: Classificacao = dspy.OutputField(
        desc="suspeita significa apenas encaminhar o alerta para revisão humana"
    )
    prioridade: Prioridade = dspy.OutputField(desc="alta, media ou baixa")
    justificativa: str = dspy.OutputField(
        desc="Justificativa curta, padronizada e não acusatória"
    )
    evidencias: list[str] = dspy.OutputField(
        desc="Lista de sinais objetivos usados na triagem"
    )


class TriagemTradeSurveillance(dspy.Module):
    """Programa DSPy compilável para triagem assistiva de alertas."""

    def __init__(self) -> None:
        super().__init__()
        self.avaliar = dspy.ChainOfThought(AvaliarAlertaTrade)

    def forward(
        self,
        operacao_realizada: str,
        data_operacao: str,
        data_fato_relevante: str,
        comportamento_historico: str,
        variacao_ativo_pct: float,
        relacao_cliente_companhia: str,
    ) -> dspy.Prediction:
        return self.avaliar(
            operacao_realizada=operacao_realizada,
            data_operacao=data_operacao,
            data_fato_relevante=data_fato_relevante,
            comportamento_historico=comportamento_historico,
            variacao_ativo_pct=variacao_ativo_pct,
            relacao_cliente_companhia=relacao_cliente_companhia,
        )


@dataclass(frozen=True)
class SinaisRisco:
    dias_antes_fato: int
    janela_temporal: bool
    movimento_favoravel_material: bool
    relacao_forte: bool
    relacao_indireta: bool
    anomalia_historica: bool
    pontuacao: int


@dataclass(frozen=True)
class ResultadoRegra:
    classificacao: Classificacao
    prioridade: Prioridade
    justificativa: str
    evidencias: list[str]
    sinais: SinaisRisco


def normalizar(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def extrair_campo(prompt_final: str, campo: str) -> str:
    """Extrai um InputField do texto gerado pelo ChatAdapter do DSPy."""
    pattern = (
        rf"\[\[ ## {re.escape(campo)} ## \]\]\s*"
        rf"(.*?)(?=\n\n\[\[ ##|\n\nRespond with|\Z)"
    )
    match = re.search(pattern, prompt_final, flags=re.DOTALL)
    return match.group(1).strip() if match else ""


def calcular_sinais(
    operacao_realizada: str,
    data_operacao: str,
    data_fato_relevante: str,
    comportamento_historico: str,
    variacao_ativo_pct: float,
    relacao_cliente_companhia: str,
) -> SinaisRisco:
    operacao = normalizar(operacao_realizada)
    historico = normalizar(comportamento_historico)
    relacao = normalizar(relacao_cliente_companhia)

    dias_antes = (date.fromisoformat(data_fato_relevante) - date.fromisoformat(data_operacao)).days
    janela_temporal = 0 < dias_antes <= 30

    compra = "compra" in operacao
    venda = "venda" in operacao
    movimento_favoravel = (
        (compra and variacao_ativo_pct >= 5.0)
        or (venda and variacao_ativo_pct <= -5.0)
    )

    termos_relacao_forte = (
        "diretor",
        "cfo",
        "administrador",
        "membro do conselho",
        "conselheiro",
        "tesouraria",
        "financas",
        "parente de executivo",
    )
    termos_relacao_indireta = ("consultor", "fornecedor estrategico", "assessor")
    relacao_forte = any(term in relacao for term in termos_relacao_forte)
    relacao_indireta = (
        not relacao_forte and any(term in relacao for term in termos_relacao_indireta)
    )

    termos_anomalia = (
        "fora do padrao",
        "primeira operacao",
        "sem historico",
        "volume atipico",
        "acima do padrao",
        "vezes o volume",
    )
    anomalia = any(term in historico for term in termos_anomalia)

    pontuacao = 0
    pontuacao += 2 if janela_temporal else 0
    pontuacao += 2 if movimento_favoravel else 0
    pontuacao += 2 if relacao_forte else 0
    pontuacao += 1 if relacao_indireta else 0
    pontuacao += 1 if anomalia else 0

    return SinaisRisco(
        dias_antes_fato=dias_antes,
        janela_temporal=janela_temporal,
        movimento_favoravel_material=movimento_favoravel,
        relacao_forte=relacao_forte,
        relacao_indireta=relacao_indireta,
        anomalia_historica=anomalia,
        pontuacao=pontuacao,
    )


def aplicar_politica_local(
    operacao_realizada: str,
    data_operacao: str,
    data_fato_relevante: str,
    comportamento_historico: str,
    variacao_ativo_pct: float,
    relacao_cliente_companhia: str,
) -> ResultadoRegra:
    """Política sintética e explicável usada pelo DummyLM da POC."""
    sinais = calcular_sinais(
        operacao_realizada,
        data_operacao,
        data_fato_relevante,
        comportamento_historico,
        variacao_ativo_pct,
        relacao_cliente_companhia,
    )

    classificacao: Classificacao = (
        "suspeita" if sinais.pontuacao >= 5 else "nao_suspeita"
    )
    if sinais.pontuacao >= 6:
        prioridade: Prioridade = "alta"
    elif sinais.pontuacao == 5:
        prioridade = "media"
    else:
        prioridade = "baixa"

    evidencias: list[str] = []
    if sinais.janela_temporal:
        evidencias.append(
            f"Temporalidade: operação {sinais.dias_antes_fato} dia(s) antes do fato relevante."
        )
    elif sinais.dias_antes_fato <= 0:
        evidencias.append("Temporalidade: operação posterior ou no dia da divulgação pública.")
    else:
        evidencias.append("Temporalidade: operação fora da janela sintética de 30 dias.")

    if sinais.relacao_forte or sinais.relacao_indireta:
        evidencias.append(f"Relação: {relacao_cliente_companhia}.")
    else:
        evidencias.append("Relação: nenhuma relação relevante informada.")

    if sinais.anomalia_historica:
        evidencias.append(f"Anomalia histórica: {comportamento_historico}.")

    if sinais.movimento_favoravel_material:
        evidencias.append(
            "Movimento favorável: direção da operação alinhada a variação material "
            f"de {variacao_ativo_pct:+.2f}% após a divulgação."
        )

    if classificacao == "suspeita":
        justificativa = (
            f"Priorizar revisão humana (score sintético {sinais.pontuacao}/8): "
            "há combinação de sinais objetivos; o alerta não representa conclusão de ilícito."
        )
    else:
        justificativa = (
            f"Manter em baixa prioridade (score sintético {sinais.pontuacao}/8): "
            "os sinais combinados não atingiram o limiar da POC."
        )

    return ResultadoRegra(
        classificacao=classificacao,
        prioridade=prioridade,
        justificativa=justificativa,
        evidencias=evidencias,
        sinais=sinais,
    )


class TradeSurveillanceDummyLM(DummyLM):
    """DummyLM nativo com comportamento determinístico e sensível a demos."""

    def __init__(self) -> None:
        super().__init__(answers={})

    def forward(self, prompt=None, messages=None, **kwargs):
        messages = messages or [{"role": "user", "content": prompt or ""}]
        final_message = messages[-1].get("content", "")
        possui_demos = any(
            message.get("role") == "assistant" for message in messages[:-1]
        )

        if possui_demos:
            resultado = aplicar_politica_local(
                operacao_realizada=extrair_campo(final_message, "operacao_realizada"),
                data_operacao=extrair_campo(final_message, "data_operacao"),
                data_fato_relevante=extrair_campo(final_message, "data_fato_relevante"),
                comportamento_historico=extrair_campo(
                    final_message, "comportamento_historico"
                ),
                variacao_ativo_pct=float(
                    extrair_campo(final_message, "variacao_ativo_pct")
                ),
                relacao_cliente_companhia=extrair_campo(
                    final_message, "relacao_cliente_companhia"
                ),
            )
            resposta = {
                "reasoning": "Aplicar política sintética somente para triagem e revisão humana.",
                "classificacao": resultado.classificacao,
                "prioridade": resultado.prioridade,
                "justificativa": resultado.justificativa,
                "evidencias": resultado.evidencias,
            }
        else:
            # Baseline propositalmente conservador para tornar visível o efeito
            # mecânico da inserção de demos pelo compilador.
            resposta = {
                "reasoning": "Sem demonstrações compiladas; usar baseline conservador.",
                "classificacao": "nao_suspeita",
                "prioridade": "baixa",
                "justificativa": "Baseline sem calibração; manter para avaliação humana.",
                "evidencias": [],
            }

        self.answers = {"": resposta}
        return super().forward(prompt=prompt, messages=messages, **kwargs)


INPUTS = (
    "operacao_realizada",
    "data_operacao",
    "data_fato_relevante",
    "comportamento_historico",
    "variacao_ativo_pct",
    "relacao_cliente_companhia",
)


CASOS_SINTETICOS = [
    # Oito casos de treino.
    dict(
        operacao_realizada="Compra de 50.000 ações ABCD3",
        data_operacao="2026-01-10",
        data_fato_relevante="2026-01-20",
        comportamento_historico="Volume 8 vezes o volume médio; fora do padrão",
        variacao_ativo_pct=18.0,
        relacao_cliente_companhia="Diretor financeiro da companhia",
    ),
    dict(
        operacao_realizada="Compra de 200 ações EFGH3",
        data_operacao="2026-02-13",
        data_fato_relevante="2026-02-10",
        comportamento_historico="Operação recorrente e compatível com o histórico",
        variacao_ativo_pct=2.0,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
    dict(
        operacao_realizada="Venda de 30.000 ações IJKL4",
        data_operacao="2026-03-05",
        data_fato_relevante="2026-03-10",
        comportamento_historico="Primeira operação e volume atípico",
        variacao_ativo_pct=-12.0,
        relacao_cliente_companhia="Parente de executivo CFO",
    ),
    dict(
        operacao_realizada="Compra de 1.000 ações MNOP3",
        data_operacao="2026-01-01",
        data_fato_relevante="2026-03-15",
        comportamento_historico="Operação recorrente e compatível com o histórico",
        variacao_ativo_pct=7.0,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
    dict(
        operacao_realizada="Compra de 18.000 ações QRST3",
        data_operacao="2026-04-08",
        data_fato_relevante="2026-04-10",
        comportamento_historico="Volume acima do padrão histórico",
        variacao_ativo_pct=9.0,
        relacao_cliente_companhia="Empregado da área de finanças",
    ),
    dict(
        operacao_realizada="Compra de 9.000 ações UVWX3",
        data_operacao="2026-05-09",
        data_fato_relevante="2026-05-10",
        comportamento_historico="Primeira operação no ativo",
        variacao_ativo_pct=6.0,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
    dict(
        operacao_realizada="Venda de 22.000 ações YZAB4",
        data_operacao="2026-06-08",
        data_fato_relevante="2026-06-10",
        comportamento_historico="Volume atípico e fora do padrão",
        variacao_ativo_pct=-8.0,
        relacao_cliente_companhia="Fornecedor estratégico e consultor",
    ),
    dict(
        operacao_realizada="Compra de 100 ações CDEF3",
        data_operacao="2026-07-09",
        data_fato_relevante="2026-07-10",
        comportamento_historico="Operação recorrente e de pequeno valor",
        variacao_ativo_pct=1.0,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
    # Cinco casos de holdout, não usados na compilação.
    dict(
        operacao_realizada="Compra de 75.000 ações GHIK3",
        data_operacao="2026-08-03",
        data_fato_relevante="2026-08-10",
        comportamento_historico="Volume 12 vezes o volume médio; fora do padrão",
        variacao_ativo_pct=22.0,
        relacao_cliente_companhia="Membro do conselho de administração",
    ),
    dict(
        operacao_realizada="Venda de 400 ações LMNO4",
        data_operacao="2026-08-14",
        data_fato_relevante="2026-08-10",
        comportamento_historico="Operação recorrente e compatível com o histórico",
        variacao_ativo_pct=-10.0,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
    dict(
        operacao_realizada="Venda de 40.000 ações PQRS3",
        data_operacao="2026-08-05",
        data_fato_relevante="2026-08-20",
        comportamento_historico="Primeira operação e volume atípico",
        variacao_ativo_pct=-7.0,
        relacao_cliente_companhia="Empregado da tesouraria",
    ),
    dict(
        operacao_realizada="Compra de 11.000 ações TUVW3",
        data_operacao="2026-08-08",
        data_fato_relevante="2026-08-20",
        comportamento_historico="Primeira operação no ativo",
        variacao_ativo_pct=6.0,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
    dict(
        operacao_realizada="Compra de 250 ações XYZA3",
        data_operacao="2026-08-01",
        data_fato_relevante="2026-08-21",
        comportamento_historico="Operação recorrente e compatível com o histórico",
        variacao_ativo_pct=1.5,
        relacao_cliente_companhia="Nenhuma relação informada",
    ),
]


def criar_example(caso: dict) -> dspy.Example:
    gold = aplicar_politica_local(**caso)
    return dspy.Example(
        **caso,
        classificacao=gold.classificacao,
        prioridade=gold.prioridade,
        justificativa=gold.justificativa,
        evidencias=gold.evidencias,
    ).with_inputs(*INPUTS)


DATASET = [criar_example(caso) for caso in CASOS_SINTETICOS]


def tipos_evidencia_esperados(example: dspy.Example) -> set[str]:
    sinais = calcular_sinais(**example.inputs())
    expected = {"temporalidade", "relacao"}
    if sinais.anomalia_historica:
        expected.add("anomalia historica")
    if sinais.movimento_favoravel_material:
        expected.add("movimento favoravel")
    return expected


def tipos_evidencia_preditos(prediction: dspy.Prediction) -> set[str]:
    return {
        normalizar(str(item).split(":", maxsplit=1)[0])
        for item in prediction.evidencias
        if ":" in str(item)
    }


def completude_evidencias(example: dspy.Example, prediction: dspy.Prediction) -> float:
    expected = tipos_evidencia_esperados(example)
    predicted = tipos_evidencia_preditos(prediction)
    return len(expected & predicted) / len(expected) if expected else 1.0


def metrica_triagem(
    example: dspy.Example, prediction: dspy.Prediction, trace=None
) -> bool:
    """Métrica de compilação: decisão, prioridade e evidências mínimas."""
    decisao_correta = (
        prediction.classificacao == example.classificacao
        and prediction.prioridade == example.prioridade
    )
    if example.classificacao == "suspeita":
        return decisao_correta and completude_evidencias(example, prediction) >= 0.75
    return decisao_correta


def avaliar(programa: dspy.Module, exemplos: list[dspy.Example]) -> dict:
    registros = []
    tempos_ms = []

    for indice, example in enumerate(exemplos, start=1):
        inicio = time.perf_counter_ns()
        prediction = programa(**example.inputs())
        tempos_ms.append((time.perf_counter_ns() - inicio) / 1_000_000)
        registros.append((indice, example, prediction))

    positivos = sum(ex.classificacao == "suspeita" for _, ex, _ in registros)
    negativos = len(registros) - positivos
    tp = sum(
        ex.classificacao == "suspeita" and pred.classificacao == "suspeita"
        for _, ex, pred in registros
    )
    fp = sum(
        ex.classificacao == "nao_suspeita" and pred.classificacao == "suspeita"
        for _, ex, pred in registros
    )
    concordancias = sum(
        ex.classificacao == pred.classificacao and ex.prioridade == pred.prioridade
        for _, ex, pred in registros
    )
    completudes = [
        completude_evidencias(ex, pred)
        for _, ex, pred in registros
        if ex.classificacao == "suspeita"
    ]

    return {
        "registros": registros,
        "recall_confirmados": tp / positivos if positivos else 0.0,
        "taxa_falso_positivo": fp / negativos if negativos else 0.0,
        "concordancia_especialistas": concordancias / len(registros),
        "completude_evidencias": statistics.mean(completudes) if completudes else 1.0,
        "tempo_medio_ms": statistics.mean(tempos_ms),
    }


def quantidade_demos(programa: dspy.Module) -> int:
    return len(programa.avaliar.predict.demos)


def imprimir_alertas(titulo: str, avaliacao: dict) -> None:
    print(f"\n{titulo}")
    print("-" * len(titulo))
    for indice, example, prediction in avaliacao["registros"]:
        print(f"Alerta {indice}: {example.operacao_realizada}")
        print(
            f"  Esperado : {example.classificacao} / prioridade {example.prioridade}"
        )
        print(
            f"  Predito  : {prediction.classificacao} / prioridade {prediction.prioridade}"
        )
        print(f"  Justif.  : {prediction.justificativa}")
        print(f"  Evidências ({len(prediction.evidencias)}):")
        for evidencia in prediction.evidencias:
            print(f"    - {evidencia}")


def imprimir_metricas(titulo: str, avaliacao: dict) -> None:
    print(f"\n{titulo}")
    print("-" * len(titulo))
    print(f"Recall de casos confirmados     : {avaliacao['recall_confirmados']:.1%}")
    print(f"Taxa de falso positivo          : {avaliacao['taxa_falso_positivo']:.1%}")
    print(
        "Concordância c/ especialistas* : "
        f"{avaliacao['concordancia_especialistas']:.1%}"
    )
    print(f"Completude das evidências       : {avaliacao['completude_evidencias']:.1%}")
    print(f"Tempo médio de análise          : {avaliacao['tempo_medio_ms']:.3f} ms")
    print("* Rótulos especialistas sintéticos da política da POC.")


def main() -> None:
    random.seed(42)
    dspy.settings.configure(lm=TradeSurveillanceDummyLM())

    trainset = DATASET[:8]
    holdout = DATASET[8:]

    programa_base = TriagemTradeSurveillance()
    avaliacao_base = avaliar(programa_base, holdout)

    optimizer = dspy.BootstrapFewShot(
        metric=metrica_triagem,
        max_bootstrapped_demos=2,
        max_labeled_demos=4,
        max_rounds=1,
        max_errors=8,
    )

    inicio_compilacao = time.perf_counter()
    programa_compilado = optimizer.compile(
        student=TriagemTradeSurveillance(), trainset=trainset
    )
    tempo_compilacao_ms = (time.perf_counter() - inicio_compilacao) * 1_000
    avaliacao_compilada = avaliar(programa_compilado, holdout)

    print("=" * 78)
    print("POC DSPy LOCAL - TRADE SURVEILLANCE / INSIDER TRADING")
    print("=" * 78)
    print("FINALIDADE: triagem e priorização para revisão humana, não acusação.")
    print(f"DSPy                    : {dspy.__version__}")
    print("LM                       : TradeSurveillanceDummyLM (zero rede / zero API)")
    print(f"Treino / holdout         : {len(trainset)} / {len(holdout)}")
    print(
        f"Demos antes / depois     : {quantidade_demos(programa_base)} / "
        f"{quantidade_demos(programa_compilado)}"
    )
    print(f"Tempo de compilação      : {tempo_compilacao_ms:.3f} ms")

    imprimir_alertas("ALERTAS - PIPELINE NÃO COMPILADO", avaliacao_base)
    imprimir_metricas("MÉTRICAS - PIPELINE NÃO COMPILADO", avaliacao_base)
    imprimir_alertas("ALERTAS - PIPELINE COMPILADO", avaliacao_compilada)
    imprimir_metricas("MÉTRICAS - PIPELINE COMPILADO", avaliacao_compilada)

    # Autotestes de regressão da POC.
    assert quantidade_demos(programa_base) == 0
    assert quantidade_demos(programa_compilado) > 0
    assert avaliacao_base["recall_confirmados"] == 0.0
    assert avaliacao_compilada["recall_confirmados"] == 1.0
    assert avaliacao_compilada["taxa_falso_positivo"] == 0.0
    assert avaliacao_compilada["concordancia_especialistas"] == 1.0
    assert avaliacao_compilada["completude_evidencias"] == 1.0

    print("\nAUTOTESTE: OK - pipeline, compilação, métricas e governança validados.")
    print(
        "AVISO: resultados sintéticos; qualquer alerta real exige investigação e "
        "decisão humana independente."
    )


if __name__ == "__main__":
    main()
