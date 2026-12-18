from rag.numeros import confere, eh_ano, extrair_numeros


def _um(texto):
    numeros = extrair_numeros(texto)
    assert len(numeros) == 1, numeros
    return numeros[0]


def test_formatos_brasileiros():
    assert _um("R$ 1.234,56").bruto == 1234.56
    assert _um("lucro de 10.512").bruto == 10512
    assert _um("R$ 10,5 bilhões").absoluto == 10.5e9
    assert _um("R$ 3,2 bi").absoluto == 3.2e9
    assert _um("R$ 850 milhões").absoluto == 850e6
    assert _um("R$ 1.234 MM").absoluto == 1234e6
    assert _um("margem de 12,3%").percentual


def test_ignora_periodos_e_codigos():
    assert extrair_numeros("no 3T25 contra o 2T25") == []
    assert extrair_numeros("PETR4 e WEGE3") == []


def test_anos():
    assert eh_ano(_um("em 2025"))
    assert not eh_ano(_um("R$ 2025 milhões"))


def test_arredondamento_entre_escalas():
    tabela = _um("10.512")  # coluna em R$ milhões
    assert confere(_um("R$ 10,5 bilhões"), tabela)
    assert confere(_um("R$ 10.512 milhões"), tabela)
    assert not confere(_um("R$ 10,8 bilhões"), tabela)
    assert not confere(_um("R$ 11,5 bilhões"), tabela)


def test_fonte_arredondada():
    # resposta com mais precisão que o trecho: "10.860.809 mil" contra "10.860,8 milhões"
    assert confere(_um("10.860.809 mil"), _um("R$ 10.860,8 milhões"))
    assert not confere(_um("10.990.000 mil"), _um("R$ 10.860,8 milhões"))


def test_percentual():
    assert confere(_um("12,3%"), _um("12,34"))
    assert not confere(_um("12,3%"), _um("13,1"))


def test_escala_passa_para_o_pedaco_seguinte():
    from rag.ingestao import escala_da_linha, escalas_por_trecho

    assert escala_da_linha("Em R$ milhões Extraordinários Efeitos fiscais") == "R$ milhões"
    assert escala_da_linha("Em US$ milhões, exceto quando indicado") == "US$ milhões"
    assert escala_da_linha("Lucro Líquido 12.164 452 - - 12.617") is None
    pedacos = ["Conciliação\nEm R$ milhões Contábil Gerencial\nProduto Bancário 48.652",
               "Lucro Líquido 12.164 452 - - 12.617"]
    assert escalas_por_trecho(pedacos, ["R$ milhões"]) == ["R$ milhões", "R$ milhões"]
