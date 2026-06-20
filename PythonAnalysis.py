"""
ANÁLISE DE TARGETING DO DESENROLA FAIXA 1
=========================================
Hipótese: estados com maior inadimplência pré-programa apresentaram
maior takeup do Faixa 1.

Estrutura de dados:
  df_credito   → carteira de crédito SCR (UF × cliente × porte × modalidade × mês)
  df_desenrola → volumes renegociados no programa (UF × tipo × mês)
  df_elegivel  → estoque do público-alvo F1 (UF × mês)
  df_painel    → painel UF × mês com takeup e variáveis pré
  df_cross     → cross-section, 1 linha por UF (base das regressões)
"""

# Muitos imports (daora)
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import xlrd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.patches import Patch
import matplotlib.dates as mdates

# Códigos autorais, desenvolvidos em conjunto por Antonio Cesar e Rodrigo Carvalho
# Uso do IDE Spyder e VSCode (Data Wrangler; Jupyter)
# Última modificação: 14/05/2026 às 11:30
# Olá Jhonathan Olá Mumu

# ============================================================
# 0. CONFIGURAÇÃO
# ============================================================

# Para visualização dos dados, deve-se modificar o destino da PASTA
# Construímos uma pasta com todos os excels dentro. É a forma correta de se ler.
PASTA = 'C:/Users/antce/Downloads/Insper Data Trabalho'
#PASTA = '/Users/rodrigodecarvalhofilho/Downloads/Insper Data Trabalho'

COLUNAS_REMOVER = [
    'tcb', 'sr', 'cnae_secao', 'cnae_subclasse', 'origem', 'indexador',
    'a_vencer_ate_90_dias', 'a_vencer_de_91_ate_360_dias',
    'a_vencer_de_361_ate_1080_dias', 'a_vencer_de_1081_ate_1800_dias',
    'a_vencer_de_1801_ate_5400_dias', 'a_vencer_acima_de_5400_dias',
    'numero_de_operacoes'
]

MODALIDADES_F1 = [
    'PF - Cartão de crédito',
    'PF - Empréstimo sem consignação em folha',
    'PF - Outros créditos',
]

PORTES_BAIXA_RENDA = [
    'PF - Até 1 salário mínimo',
    'PF - Mais de 1 a 2 salários mínimos',
    'PF - Sem rendimento',
]

UF_PARA_REGIAO = {
    'AC': 'Norte', 'AM': 'Norte', 'AP': 'Norte', 'PA': 'Norte',
    'RO': 'Norte', 'RR': 'Norte', 'TO': 'Norte',
    'AL': 'Nordeste', 'BA': 'Nordeste', 'CE': 'Nordeste', 'MA': 'Nordeste',
    'PB': 'Nordeste', 'PE': 'Nordeste', 'PI': 'Nordeste', 'RN': 'Nordeste',
    'SE': 'Nordeste',
    'DF': 'Centro-Oeste', 'GO': 'Centro-Oeste',
    'MS': 'Centro-Oeste', 'MT': 'Centro-Oeste',
    'ES': 'Sudeste', 'MG': 'Sudeste', 'RJ': 'Sudeste', 'SP': 'Sudeste',
    'PR': 'Sul', 'RS': 'Sul', 'SC': 'Sul',
}

JANELA_PRE = [f'2023-{m:02d}' for m in range(1, 8)]      # jan a jul/2023
JANELA_PROGRAMA = (
    [f'2023-{m:02d}' for m in range(9, 13)] +             # set a dez/2023
    [f'2024-{m:02d}' for m in range(1, 13)]               # jan a dez/2024
)


# ============================================================
# 1. CARREGAR SCR → df_credito
# ============================================================

def carregar_scr(ano, mes):
    """Carrega um mês do SCR e agrega por UF × cliente × porte × modalidade."""
    nome = f'planilha_{ano}{mes:02d}.csv'
    df = pd.read_csv(
        os.path.join(PASTA, nome),
        sep=';', encoding='utf-8-sig', decimal=','
    )
    df = df.drop(columns=COLUNAS_REMOVER)
    df['porte'] = df['porte'].str.strip()
    
    return df.groupby(
        ['data_base', 'uf', 'cliente', 'porte', 'modalidade'],
        as_index=False
    ).agg(
        carteira_ativa=('carteira_ativa', 'sum'),
        carteira_inadimplida=('carteira_inadimplida_arrastada', 'sum'),
    )


periodos = [(2023, m) for m in range(1, 13)] + [(2024, m) for m in range(1, 13)]
dfs = []
for ano, mes in periodos:
    print(f'Carregando SCR {ano}-{mes:02d}...')
    dfs.append(carregar_scr(ano, mes))

df_credito = pd.concat(dfs, ignore_index=True)
df_credito['data_base'] = df_credito['data_base'].str[:7]
del dfs, ano, mes, periodos


# ============================================================
# 2. CARREGAR DESENROLA → df_desenrola
# ============================================================

df_desenrola = pd.read_csv(
    os.path.join(PASTA, 'dados_desenrola.csv'),
    sep=';', encoding='utf-8', decimal=','
)
df_desenrola.columns = df_desenrola.columns.str.lower()

# Colapsa bancos: agrega por data × tipo × UF
df_desenrola = (
    df_desenrola.groupby(
        ['data_base', 'tipo_desenrola', 'unidade_federacao'],
        as_index=False
    )
    .agg(
        numero_operacoes=('numero_operacoes', 'sum'),
        volume_operacoes=('volume_operacoes', 'sum'),
    )
    .rename(columns={'unidade_federacao': 'uf'})
)

# Converte data 202309 (int) → '2023-09' (string)
df_desenrola['data_base'] = df_desenrola['data_base'].astype(str)
df_desenrola['data_base'] = (
    df_desenrola['data_base'].str[:4] + '-' + df_desenrola['data_base'].str[4:]
)


# ============================================================
# 3. ESTOQUE ELEGÍVEL POR UF × MÊS → df_elegivel
# ============================================================

filtro_alvo = (
    (df_credito['cliente'] == 'PF') &
    (df_credito['modalidade'].isin(MODALIDADES_F1)) &
    (df_credito['porte'].isin(PORTES_BAIXA_RENDA))
)

df_elegivel = (
    df_credito[filtro_alvo]
    .groupby(['data_base', 'uf'], as_index=False)
    .agg(
        estoque_elegivel=('carteira_inadimplida', 'sum'),
        carteira_segmento=('carteira_ativa', 'sum'),
    )
)


# ============================================================
# 4. MÉTRICAS PRÉ-PROGRAMA POR UF → metricas_pre
# ============================================================
# Uma observação por UF, contendo:
#   inad_pre         → taxa de inadimplência média jan-jul/2023
#   estoque_pre_med  → estoque elegível médio jan-jul/2023

metricas_pre = (
    df_elegivel[df_elegivel['data_base'].isin(JANELA_PRE)]
    .groupby('uf', as_index=False)
    .agg(
        soma_inad=('estoque_elegivel', 'sum'),
        soma_carteira=('carteira_segmento', 'sum'),
        estoque_pre_med=('estoque_elegivel', 'mean'),
    )
)
metricas_pre['inad_pre'] = (
    metricas_pre['soma_inad'] / metricas_pre['soma_carteira']
)
metricas_pre = metricas_pre[['uf', 'inad_pre', 'estoque_pre_med']]


# ============================================================
# 5. PAINEL UF × MÊS → df_painel
# ============================================================
# Junta Desenrola F1 + estoque elegível + inad_pre num só painel.

df_painel = (
    df_desenrola[df_desenrola['tipo_desenrola'] == 1]
    .merge(df_elegivel, on=['data_base', 'uf'], how='left')
    .merge(metricas_pre[['uf', 'inad_pre']], on='uf', how='left')
)
df_painel['takeup'] = df_painel['volume_operacoes'] / df_painel['estoque_elegivel']
df_painel['regiao'] = df_painel['uf'].map(UF_PARA_REGIAO)


# ============================================================
# 6. CROSS-SECTION → df_cross
# ============================================================
# Uma observação por UF. Volume acumulado durante o programa,
# dividido pelo estoque elegível médio pré-programa.

df_cross = (
    df_painel[df_painel['data_base'].isin(JANELA_PROGRAMA)]
    .groupby('uf', as_index=False)
    .agg(volume_acum=('volume_operacoes', 'sum'))
    .merge(metricas_pre, on='uf')
)
df_cross['takeup_acum'] = df_cross['volume_acum'] / df_cross['estoque_pre_med']
df_cross['regiao'] = df_cross['uf'].map(UF_PARA_REGIAO)


# ============================================================
# 7. SANITY CHECKS
# ============================================================

print("\n" + "=" * 60)
print("INADIMPLÊNCIA PRÉ-PROGRAMA POR UF")
print("=" * 60)
print(
    df_cross[['uf', 'regiao', 'inad_pre']]
    .sort_values('inad_pre', ascending=False)
    .to_string(index=False)
)

print("\n" + "=" * 60)
print("TAKEUP CUMULATIVO POR UF")
print("=" * 60)
print(
    df_cross[['uf', 'regiao', 'inad_pre', 'takeup_acum']]
    .sort_values('takeup_acum', ascending=False)
    .to_string(index=False)
)

corr_bruta = df_cross[['inad_pre', 'takeup_acum']].corr().iloc[0, 1]
print(f"\nCorrelação bruta inad_pre × takeup_acum: {corr_bruta:.3f}")

# ============================================================
# 8. PIB PER CAPITA 2022 + REGRESSÕES FINAIS
# ============================================================

# --- 8.1 PIB total 2022 por UF (IBGE Contas Regionais, em R$ milhões) ---

MAPA_NOME_UF = {
    'Rondônia': 'RO', 'Acre': 'AC', 'Amazonas': 'AM', 'Roraima': 'RR',
    'Pará': 'PA', 'Amapá': 'AP', 'Tocantins': 'TO', 'Maranhão': 'MA',
    'Piauí': 'PI', 'Ceará': 'CE', 'Rio Grande do Norte': 'RN',
    'Paraíba': 'PB', 'Pernambuco': 'PE', 'Alagoas': 'AL', 'Sergipe': 'SE',
    'Bahia': 'BA', 'Minas Gerais': 'MG', 'Espírito Santo': 'ES',
    'Rio de Janeiro': 'RJ', 'São Paulo': 'SP', 'Paraná': 'PR',
    'Santa Catarina': 'SC', 'Rio Grande do Sul': 'RS',
    'Mato Grosso do Sul': 'MS', 'Mato Grosso': 'MT',
    'Goiás': 'GO', 'Distrito Federal': 'DF'
}

df_raw = pd.read_excel(
    os.path.join(PASTA, 'PIB_IBGE.xlsx'), header=None
)

rows_pib = []
for _, row in df_raw.iterrows():
    nome_strip = str(row[0]).strip()
    if nome_strip in MAPA_NOME_UF:
        rows_pib.append({
            'uf': MAPA_NOME_UF[nome_strip],
            'pib_total_mi': row[13]          # coluna 13 = ano 2022
        })

df_pib = pd.DataFrame(rows_pib)             # PIB em R$ milhões

# --- 8.2 Carregar população 2024 (proxy de 2022) ---

UFS_VALIDAS = list(MAPA_NOME_UF.keys())

df_pop_pib = pd.read_excel(
    os.path.join(PASTA, 'POP2024_20241230.xls'),
    sheet_name='BRASIL E UFs',
    header=1
).iloc[:, :2]
df_pop_pib.columns = ['uf_nome', 'populacao']
df_pop_pib = df_pop_pib[df_pop_pib['uf_nome'].isin(UFS_VALIDAS)].copy()
df_pop_pib['uf'] = df_pop_pib['uf_nome'].map(MAPA_NOME_UF)
df_pop_pib = df_pop_pib[['uf', 'populacao']]


# --- 8.3 PIB per capita e log ---

df_pib = df_pib.merge(df_pop_pib, on='uf')
# R$ milhões × 1.000.000 / pessoas = R$ por pessoa
df_pib['pib_pc_2022'] = (df_pib['pib_total_mi'] * 1_000_000) / df_pib['populacao']
df_pib['log_pib_pc']  = np.log(df_pib['pib_pc_2022'])
df_pib = df_pib[['uf', 'pib_pc_2022', 'log_pib_pc']]


# --- 8.4 Adicionar ao df_cross ---

df_cross = df_cross.merge(df_pib, on='uf', how='left')


# --- 8.5 Sanity check ---

print("\n" + "=" * 60)
print("PIB PER CAPITA 2022 POR UF (ordenado)")
print("=" * 60)
print(
    df_cross[['uf', 'regiao', 'pib_pc_2022', 'inad_pre', 'takeup_acum']]
    .sort_values('pib_pc_2022', ascending=False)
    .assign(pib_pc_2022=lambda x: x['pib_pc_2022'].round(0).astype(int))
    .to_string(index=False)
)

corr_pib_takeup = df_cross[['pib_pc_2022', 'takeup_acum']].corr().iloc[0, 1]
corr_pib_inad   = df_cross[['pib_pc_2022', 'inad_pre']].corr().iloc[0, 1]
print(f"\nCorrelação pib_pc × takeup_acum : {corr_pib_takeup:.3f}")
print(f"Correlação pib_pc × inad_pre    : {corr_pib_inad:.3f}  (esperado negativo)")


# --- 8.6 Regressões ---

print("\n\n" + "#" * 60)
print("# SPEC 1 — CROSS-SECTION BASELINE")
print("# takeup_acum_i = α + β · inad_pré_i + ε_i")
print("#" * 60)
m1 = smf.ols('takeup_acum ~ inad_pre', data=df_cross).fit(cov_type='HC1')
print(m1.summary())

print("\n\n" + "#" * 60)
print("# SPEC 2 — + LOG(PIB PER CAPITA)")
print("# takeup_acum_i = α + β₁ · inad_pré_i + β₂ · log(PIB pc)_i + ε_i")
print("#" * 60)
m2 = smf.ols(
    'takeup_acum ~ inad_pre + log_pib_pc', data=df_cross
).fit(cov_type='HC1')
print(m2.summary())


# --- 8.7 Resumo comparativo ---

print("\n\n" + "=" * 60)
print("RESUMO — COEFICIENTES DAS DUAS ESPECIFICAÇÕES")
print("=" * 60)

resumo = pd.DataFrame({
    'Spec':           ['1. Baseline', '2. + log(PIB pc)'],
    'β (inad_pre)':   [m1.params['inad_pre'],    m2.params['inad_pre']],
    'SE (inad_pre)':  [m1.bse['inad_pre'],        m2.bse['inad_pre']],
    'p (inad_pre)':   [m1.pvalues['inad_pre'],    m2.pvalues['inad_pre']],
    'β (log_pib_pc)': [np.nan,                    m2.params['log_pib_pc']],
    'p (log_pib_pc)': [np.nan,                    m2.pvalues['log_pib_pc']],
    'R²':             [m1.rsquared,               m2.rsquared],
})
print(resumo.to_string(index=False))

#######################################################################
# BLOCO 9 — GRÁFICOS
#######################################################################

plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.size': 11,
})

CORES_REGIAO = {
    'Norte': '#4C72B0',
    'Nordeste': '#DD8452',
    'Centro-Oeste': '#55A467',
    'Sudeste': '#C44E52',
    'Sul': '#8172B2'
}
CORES_FAIXA = {1: '#2196F3', 2: '#FF9800', 3: '#4CAF50'}
NOMES_FAIXA = {1: 'Faixa 1', 2: 'Faixa 2', 3: 'Faixa 3'}

# === PREP: adiciona operações e per capita ao df_cross ===

df_ops_acum = (
    df_desenrola[
        (df_desenrola['tipo_desenrola'] == 1) &
        (df_desenrola['data_base'].isin(JANELA_PROGRAMA))
    ]
    .groupby('uf', as_index=False)
    .agg(operacoes_acum=('numero_operacoes', 'sum'))
)
df_cross = df_cross.merge(df_ops_acum, on='uf', how='left')
df_cross = df_cross.merge(df_pop_pib, on='uf', how='left')
df_cross['volume_pc']    = df_cross['volume_acum']    / df_cross['populacao']
df_cross['operacoes_pc'] = df_cross['operacoes_acum'] / df_cross['populacao']

legenda_regiao = [Patch(facecolor=cor, label=reg) for reg, cor in CORES_REGIAO.items()]


# ─────────────────────────────────────────────────────────────
# G1 — EVOLUÇÃO MENSAL DO VOLUME POR FAIXA
# ─────────────────────────────────────────────────────────────

df_g1 = (
    df_desenrola[df_desenrola['data_base'].isin(JANELA_PROGRAMA)]
    .groupby(['data_base', 'tipo_desenrola'], as_index=False)
    .agg(volume=('volume_operacoes', 'sum'))
)
df_g1['volume_bi'] = df_g1['volume'] / 1e9
df_g1['data_dt'] = pd.to_datetime(df_g1['data_base'] + '-01')
df_g1 = df_g1.sort_values('data_dt')

fig, ax = plt.subplots(figsize=(14, 5))
for tipo, grupo in df_g1.groupby('tipo_desenrola'):
    grupo = grupo.sort_values('data_dt')
    ax.plot(
        grupo['data_dt'], grupo['volume_bi'],
        marker='o', markersize=4, linewidth=5,
        label=NOMES_FAIXA[tipo], color=CORES_FAIXA[tipo]
    )

ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.set_title('Volume Renegociado por Faixa — Set/2023 a Dez/2024', fontsize=14, pad=12)
ax.set_xlabel('Mês')
ax.set_ylabel('R$ bilhões')
ax.tick_params(axis='x', rotation=45)
ax.legend(title='Faixa')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'R$ {x:.1f} bi'))
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G2 — PARTICIPAÇÃO DE CADA FAIXA NO VOLUME ACUMULADO
# ─────────────────────────────────────────────────────────────

COR_VOLUME = '#66BB6A'
COR_OPS    = '#EF5350'  

df_g2 = (
    df_desenrola[df_desenrola['data_base'].isin(JANELA_PROGRAMA)]
    .groupby('tipo_desenrola', as_index=False)
    .agg(volume=('volume_operacoes', 'sum'),
         operacoes=('numero_operacoes', 'sum'))
)
df_g2['faixa']     = df_g2['tipo_desenrola'].map(NOMES_FAIXA)
df_g2['volume_bi'] = df_g2['volume']    / 1e9
df_g2['ops_mi']    = df_g2['operacoes'] / 1e6
df_g2['pct_vol']   = df_g2['volume']    / df_g2['volume'].sum()    * 100
df_g2['pct_ops']   = df_g2['operacoes'] / df_g2['operacoes'].sum() * 100
df_g2['ticket']    = df_g2['volume']    / df_g2['operacoes']

fig, ax = plt.subplots(figsize=(11, 6.5))
x = np.arange(len(df_g2))
width = 0.38

bars_vol = ax.bar(x - width/2, df_g2['pct_vol'], width,
                  color=COR_VOLUME, edgecolor='white', label='Volume (R$)')
bars_ops = ax.bar(x + width/2, df_g2['pct_ops'], width,
                  color=COR_OPS, edgecolor='white', label='Nº de Operações')

for bar, pct, val in zip(bars_vol, df_g2['pct_vol'], df_g2['volume_bi']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{pct:.1f}%\nR$ {val:.1f} bi',
            ha='center', va='bottom', fontsize=10, fontweight='bold',
            color=COR_VOLUME)

for bar, pct, val in zip(bars_ops, df_g2['pct_ops'], df_g2['ops_mi']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f'{pct:.1f}%\n{val:.1f} mi ops',
            ha='center', va='bottom', fontsize=10, fontweight='bold',
            color=COR_OPS)

# Anotação do ticket médio abaixo de cada par
for i, (_, row) in enumerate(df_g2.iterrows()):
    ax.text(i, -8,
            f"Ticket médio\nR$ {row['ticket']:,.0f}".replace(',', '.'),
            ha='center', va='top', fontsize=10, fontweight='bold',
            color='#444444',
            bbox=dict(boxstyle='round,pad=0.4',
                      facecolor='#F0F0F0', edgecolor='#CCCCCC'))

ax.set_xticks(x)
ax.set_xticklabels(df_g2['faixa'], fontsize=12, fontweight='bold')
ax.set_title('Volume × Número de Operações por Faixa\n(Set/2023 – Dez/2024)',
             fontsize=13, pad=12)
ax.set_ylabel('Participação no total (%)')
ax.set_ylim(-18, 100)
ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.legend(loc='upper right', framealpha=0.95, fontsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.axhline(y=0, color='#333333', linewidth=0.8)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# G3 — VOLUME TOTAL × NÚMERO DE OPERAÇÕES POR MÊS
# ─────────────────────────────────────────────────────────────

df_g3 = (
    df_desenrola[df_desenrola['data_base'].isin(JANELA_PROGRAMA)]
    .groupby('data_base', as_index=False)
    .agg(volume=('volume_operacoes', 'sum'), operacoes=('numero_operacoes', 'sum'))
)
df_g3['volume_bi'] = df_g3['volume'] / 1e9
df_g3['ops_mil']   = df_g3['operacoes'] / 1e3

fig, ax1 = plt.subplots(figsize=(14, 5))
ax2 = ax1.twinx()

ax1.bar(df_g3['data_base'], df_g3['ops_mil'],
        color='#B0BEC5', alpha=0.7, label='Operações (mil)')
ax2.plot(df_g3['data_base'], df_g3['volume_bi'],
         color='#C44E52', marker='o', markersize=4, linewidth=2, label='Volume (R$ bi)')

ax1.set_ylabel('Número de Operações (mil)')
ax2.set_ylabel('Volume (R$ bilhões)')
ax1.tick_params(axis='x', rotation=45)
ax1.set_title('Volume e Operações Mensais — Programa Completo', fontsize=14, pad=12)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'R$ {x:.1f} bi'))

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G4 — HEATMAP: OPERAÇÕES POR REGIÃO × MÊS 
# nao lembro o que o Antonio queria indicar, conversar #
# ─────────────────────────────────────────────────────────────

df_g4 = df_desenrola[df_desenrola['data_base'].isin(JANELA_PROGRAMA)].copy()
df_g4['regiao'] = df_g4['uf'].map(UF_PARA_REGIAO)

pivot = (
    df_g4.groupby(['regiao', 'data_base'])['numero_operacoes']
    .sum()
    .unstack('data_base')
    .fillna(0)
)
pivot = pivot.reindex(['Norte', 'Nordeste', 'Centro-Oeste', 'Sudeste', 'Sul'])
pivot = pivot[sorted(pivot.columns)]

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(
    pivot, ax=ax, cmap='YlOrRd',
    linewidths=0.4, linecolor='#e0e0e0',
    annot=True, fmt='.0f', annot_kws={'size': 8},
    cbar_kws={'label': 'Número de Operações', 'shrink': 0.8}
)
ax.set_title('Número de Operações por Região × Mês (Set/2023 – Dez/2024)', fontsize=14, pad=12)
ax.set_xlabel('Mês')
ax.set_ylabel('Região')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G5 — VOLUME TOTAL POR HABITANTE (Programa Completo)
# ─────────────────────────────────────────────────────────────

df_g5 = (
    df_desenrola[df_desenrola['data_base'].isin(JANELA_PROGRAMA)]
    .groupby('uf', as_index=False)
    .agg(volume_total=('volume_operacoes', 'sum'))
    .merge(df_pop_pib, on='uf', how='left')
    .merge(df_cross[['uf', 'regiao']], on='uf', how='left')
)
df_g5['volume_pc'] = df_g5['volume_total'] / df_g5['populacao']
df_g5 = df_g5.sort_values('volume_pc', ascending=True)

fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(
    df_g5['uf'], df_g5['volume_pc'],
    color=[CORES_REGIAO[r] for r in df_g5['regiao']],
    edgecolor='white'
)
for bar in bars:
    width = bar.get_width()
    ax.text(
        width + 0.15,
        bar.get_y() + bar.get_height() / 2,
        f'R$ {width:.1f}',
        va='center', ha='left', fontsize=8, color='#333333'
    )
ax.set_xlim(0, df_g5['volume_pc'].max() * 1.20)
ax.set_title('Volume Total Renegociado por Habitante',
             fontsize=13, pad=12)
ax.set_xlabel('R$ per capita')
ax.legend(handles=legenda_regiao, loc='lower right', title='Região')
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G6 — OPERAÇÕES TOTAIS POR MIL HABITANTES (Programa Completo)
# ─────────────────────────────────────────────────────────────

df_g6 = (
    df_desenrola[df_desenrola['data_base'].isin(JANELA_PROGRAMA)]
    .groupby('uf', as_index=False)
    .agg(operacoes_total=('numero_operacoes', 'sum'))
    .merge(df_pop_pib, on='uf', how='left')
    .merge(df_cross[['uf', 'regiao']], on='uf', how='left')
)
df_g6['operacoes_pc'] = df_g6['operacoes_total'] / df_g6['populacao']
df_g6 = df_g6.sort_values('operacoes_pc', ascending=True)

fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(
    df_g6['uf'], df_g6['operacoes_pc'] * 1000,
    color=[CORES_REGIAO[r] for r in df_g6['regiao']],
    edgecolor='white'
)
for bar in bars:
    width = bar.get_width()
    ax.text(
        width + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f'{width:.2f}',
        va='center', ha='left', fontsize=8, color='#333333'
    )
ax.set_xlim(0, (df_g6['operacoes_pc'] * 1000).max() * 1.20)
ax.set_title('Número Total de Operações por Mil Habitantes',
             fontsize=13, pad=12)
ax.set_xlabel('Operações por mil habitantes')
ax.legend(handles=legenda_regiao, loc='lower right', title='Região')
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────────────────────────
# G7 — SCATTER: INAD_PRE × TAKEUP (TARGETING) — GRÁFICO CENTRAL
# ─────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 8))

for regiao, grupo in df_cross.groupby('regiao'):
    ax.scatter(
        grupo['inad_pre'], grupo['takeup_acum'],
        color=CORES_REGIAO[regiao], s=180, label=regiao, zorder=3
    )
    for _, row in grupo.iterrows():
        ax.annotate(
            row['uf'],
            (row['inad_pre'], row['takeup_acum']),
            textcoords='offset points', xytext=(5, 3),
            fontsize=8, color='#444444'
        )

x_range = np.linspace(df_cross['inad_pre'].min(), df_cross['inad_pre'].max(), 100)
y_hat = m1.params['Intercept'] + m1.params['inad_pre'] * x_range
ax.plot(x_range, y_hat, color='#333333', linestyle='--', linewidth=4)

ax.set_title('Targeting do Desenrola F1\nInadimplência Pré-Programa × Takeup Cumulativo',
             fontsize=13, pad=12)
ax.set_xlabel('Inadimplência pré-programa (jan–jul/2023)')
ax.set_ylabel('Takeup cumulativo (set/2023 – dez/2024)')
ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.legend(title='Região')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G8 — SCATTER: PIB PC × TAKEUP (REGRESSIVIDADE)
# ─────────────────────────────────────────────────────────────

m_pib = smf.ols('takeup_acum ~ log_pib_pc', data=df_cross).fit()

fig, ax = plt.subplots(figsize=(10, 8))

for regiao, grupo in df_cross.groupby('regiao'):
    ax.scatter(
        grupo['pib_pc_2022'] / 1000, grupo['takeup_acum'],
        color=CORES_REGIAO[regiao], s=80, label=regiao, zorder=3
    )
    for _, row in grupo.iterrows():
        ax.annotate(
            row['uf'],
            (row['pib_pc_2022'] / 1000, row['takeup_acum']),
            textcoords='offset points', xytext=(5, 3),
            fontsize=8, color='#444444'
        )

x_log = np.linspace(
    np.log(df_cross['pib_pc_2022'].min()),
    np.log(df_cross['pib_pc_2022'].max()), 100
)
y_hat_pib = m_pib.params['Intercept'] + m_pib.params['log_pib_pc'] * x_log
ax.plot(
    np.exp(x_log) / 1000, y_hat_pib,
    color='#333333', linestyle='--', linewidth=1.5,
    label=f"β = {m_pib.params['log_pib_pc']:.4f}  (p = {m_pib.pvalues['log_pib_pc']:.2f})"
)

ax.set_title('Regressividade do Desenrola F1\nPIB per Capita × Takeup Cumulativo',
             fontsize=13, pad=12)
ax.set_xlabel('PIB per capita 2022 (R$ mil)')
ax.set_ylabel('Takeup cumulativo (set/2023 – dez/2024)')
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.legend(title='Região')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G9 — BAR DUPLO POR REGIÃO: INAD_PRE VS TAKEUP
# ─────────────────────────────────────────────────────────────

df_g9 = (
    df_cross.groupby('regiao', as_index=False)
    .agg(inad_pre_med=('inad_pre', 'mean'), takeup_med=('takeup_acum', 'mean'))
)
ordem_regioes = ['Nordeste', 'Norte', 'Sudeste', 'Centro-Oeste', 'Sul']
df_g9 = df_g9.set_index('regiao').reindex(ordem_regioes).reset_index()

x = np.arange(len(df_g9))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
b1 = ax.bar(x - width/2, df_g9['inad_pre_med'], width,
            label='Inadimplência pré-programa', color='#C44E52', alpha=0.85)
b2 = ax.bar(x + width/2, df_g9['takeup_med'], width,
            label='Takeup cumulativo', color='#4C72B0', alpha=0.85)

for bar in b1:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
            f'{bar.get_height():.1%}', ha='center', va='bottom', fontsize=9,fontweight='bold')
for bar in b2:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
            f'{bar.get_height():.1%}', ha='center', va='bottom', fontsize=9,fontweight='bold')

ax.set_title('Inadimplência Pré-Programa vs Takeup por Região', fontsize=13, pad=12)
ax.set_xticks(x)
ax.set_xticklabels(df_g9['regiao'])
ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
ax.legend()
plt.tight_layout()
plt.show()


# ─────────────────────────────────────────────────────────────
# G10 — TABELA DE REGRESSÃO FORMATADA
# ─────────────────────────────────────────────────────────────

def estrelas(p):
    if p < 0.01:  return '***'
    elif p < 0.05: return '**'
    elif p < 0.10: return '*'
    return ''

dados = [
    ['',              'Spec 1',
     f"{m1.params['inad_pre']:.3f}{estrelas(m1.pvalues['inad_pre'])}",
     ''],
    ['inad_pre',      '',
     f"({m1.bse['inad_pre']:.3f})",
     ''],
    ['',              'Spec 2',
     f"{m2.params['inad_pre']:.3f}{estrelas(m2.pvalues['inad_pre'])}",
     f"{m2.params['log_pib_pc']:.4f}{estrelas(m2.pvalues['log_pib_pc'])}"],
    ['log(PIB pc)',   '',
     f"({m2.bse['inad_pre']:.3f})",
     f"({m2.bse['log_pib_pc']:.4f})"],
]

tabela_dados = [
    ['',              'Spec 1',           'Spec 2'],
    ['inad_pre',
     f"{m1.params['inad_pre']:.3f}{estrelas(m1.pvalues['inad_pre'])}",
     f"{m2.params['inad_pre']:.3f}{estrelas(m2.pvalues['inad_pre'])}"],
    ['',
     f"({m1.bse['inad_pre']:.3f})",
     f"({m2.bse['inad_pre']:.3f})"],
    ['log(PIB pc)',   '—',
     f"{m2.params['log_pib_pc']:.4f}{estrelas(m2.pvalues['log_pib_pc'])}"],
    ['',              '—',
     f"({m2.bse['log_pib_pc']:.4f})"],
    ['Controles',     'Nenhum',           'Log(PIB pc)'],
    ['N',             '27',               '27'],
    ['R²',            f"{m1.rsquared:.3f}", f"{m2.rsquared:.3f}"],
]

fig, ax = plt.subplots(figsize=(8, 5))
ax.axis('off')

tabela = ax.table(
    cellText=tabela_dados[1:],
    colLabels=tabela_dados[0],
    cellLoc='center', loc='center'
)
tabela.auto_set_font_size(False)
tabela.set_fontsize(11)
tabela.scale(1.3, 1.9)

for j in range(3):
    tabela[(0, j)].set_facecolor('#2c3e50')
    tabela[(0, j)].set_text_props(color='white', fontweight='bold')
for i in range(1, len(tabela_dados)):
    for j in range(3):
        if i % 2 == 0:
            tabela[(i, j)].set_facecolor('#f5f5f5')

ax.set_title(
    'Determinantes do Takeup do Desenrola F1\n(variável dependente: takeup cumulativo por UF)',
    fontsize=12, pad=20
)
ax.text(
    0.5, 0.02,
    '* p<0.10   ** p<0.05   *** p<0.01     Erros-padrão robustos (HC1) entre parênteses',
    transform=ax.transAxes, ha='center', fontsize=9, color='gray'
)
plt.tight_layout()
plt.show()



#######################################################################
# BLOCO PLACEBO — TARGETING POR FAIXA (F1 vs F2 vs F3)
#######################################################################

import matplotlib.patches as mpatches

# ── Calcula takeup e regressão para cada faixa ──────────────────────
resultados_placebo = []
dados_placebo = {}

for tipo, nome in [(1, 'Faixa 1'), (2, 'Faixa 2'), (3, 'Faixa 3')]:
    df_tipo = (
        df_desenrola[
            (df_desenrola['tipo_desenrola'] == tipo) &
            (df_desenrola['data_base'].isin(JANELA_PROGRAMA))
        ]
        .groupby('uf', as_index=False)
        .agg(volume_acum=('volume_operacoes', 'sum'))
        .merge(metricas_pre, on='uf')
        .merge(df_pib[['uf', 'log_pib_pc', 'pib_pc_2022']], on='uf', how='left')
    )
    df_tipo['takeup']  = df_tipo['volume_acum'] / df_tipo['estoque_pre_med']
    df_tipo['regiao']  = df_tipo['uf'].map(UF_PARA_REGIAO)
    dados_placebo[nome] = df_tipo

    m = smf.ols('takeup ~ inad_pre', data=df_tipo).fit(cov_type='HC1')
    ci = m.conf_int().loc['inad_pre']
    resultados_placebo.append({
        'faixa':    nome,
        'beta':     m.params['inad_pre'],
        'se':       m.bse['inad_pre'],
        'p':        m.pvalues['inad_pre'],
        'ci_low':   ci[0],
        'ci_high':  ci[1],
        'modelo':   m,
    })

df_placebo = pd.DataFrame(resultados_placebo)

print("\n" + "=" * 60)
print("PLACEBO — β(inad_pre) POR FAIXA")
print("=" * 60)
print(df_placebo[['faixa','beta','se','p']].to_string(index=False))



# ── Gráfico B: Três scatters lado a lado ─────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=False)
fig.patch.set_facecolor('white')

placebo_filtrado = [r for r in resultados_placebo if r['faixa'] != 'Faixa 1']

for ax, row in zip(axes, placebo_filtrado):
    nome = row['faixa']
    df_f = dados_placebo[nome]
    m    = row['modelo']
    #cor  = COR_F[nome]

    for regiao, grupo in df_f.groupby('regiao'):
        ax.scatter(grupo['inad_pre'], grupo['takeup'],
                   color=CORES_REGIAO[regiao], s=90, zorder=3,
                   edgecolors='white', linewidths=1.0, alpha=0.9)

    x_r = np.linspace(df_f['inad_pre'].min() * 0.97,
                      df_f['inad_pre'].max() * 1.02, 100)
    y_r = m.params['Intercept'] + m.params['inad_pre'] * x_r
    ax.plot(x_r, y_r, color='#222222', linestyle='--', linewidth=5)

    ax.set_facecolor('#F8FAFE')
    ax.set_title(f'{nome}\nβ = {row["beta"]:.3f}',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('')                                        
    ax.set_ylabel('Takeup' if nome == 'Faixa 2' else '', fontsize=10)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
    ax.grid(alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

handles = [mpatches.Patch(color=c, label=r) for r, c in CORES_REGIAO.items()]
axes[1].legend(handles=handles, loc='upper right', fontsize=8,
               title='Região', title_fontsize=8)

# Label centralizado entre os dois gráficos
fig.text(0.5, -0.02, 'Inadimplência pré-programa', ha='center', fontsize=11)

plt.tight_layout()
plt.show()


#----
df_slide = pd.read_csv(
    os.path.join(PASTA, 'planilha_202301.csv'),
    sep=';', encoding='utf-8-sig', decimal=','
)




