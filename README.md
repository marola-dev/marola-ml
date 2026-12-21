<div align="center">

<img alt="Uma pequena onda que se enrola uma vez e segue como uma linha de letras, cada uma um ponto, crescendo: desenho original feito para o marola-ml" src="docs/img/marola-ml.svg" width="300"/>

# marola-ml

**marola-gpt v0.4.0 · Mistral 5 Nano Preview (95B, MXFP4) para perguntas locais.**

<sub>marola-gpt · <a href="#building-marola-gpt">build</a> · <a href="#running-marola-gpt">execução</a> · <a href="#licença">licença</a></sub>

[![ci](https://img.shields.io/github/actions/workflow/status/marola-dev/marola-ml/ci.yml?branch=main&label=ci&style=flat-square)](https://github.com/marola-dev/marola-ml/actions/workflows/ci.yml)
[![Hugging Face: h0ffmann/marola-gpt](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-h0ffmann%2Fmarola--gpt-FFD21E?style=flat-square)](https://huggingface.co/h0ffmann/marola-gpt)
[![código: MIT](https://img.shields.io/badge/c%C3%B3digo-MIT-1682D4?style=flat-square)](#licença)
[![adaptadores: Apache--2.0](https://img.shields.io/badge/adaptadores-Apache--2.0-1682D4?style=flat-square)](#licença)

O **marola-gpt** responde localmente com Mistral 5 Nano e oferece adaptadores de texto
treinados no corpus do marola.
</div>

## Releases

| Versão | Formato | Pesos adicionados nesta release | Base necessária | Licença dos pesos |
|---|---|---:|---|---|
| [0.4.0](https://github.com/marola-dev/marola-ml/releases/tag/v0.4.0) | inferência local com GGUF MXFP4 | nenhum peso novo | [Mistral 5 Nano Preview 95B](https://huggingface.co/ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf), 53,38 GB | Mistral 5 Ecosystem Open-Weight |
| [0.3.0](https://huggingface.co/h0ffmann/marola-gpt/tree/v0.3.0) | adaptador LoRA QLoRA | `adapter_model.safetensors`, 29.42 MB (29 423 680 bytes) | Muse Glimmer 1.5 30B, 4-bit | Apache-2.0 |
| [0.2.0](https://huggingface.co/h0ffmann/marola-gpt/tree/v0.2.0) | adaptador LoRA QLoRA | `adapter_model.safetensors`, 6.70 MB | Inkling 2 Mini 4-bit, cerca de 14.4 GB | Apache-2.0 |
| [0.0.1](https://huggingface.co/h0ffmann/marola-gpt/tree/v0.0.1) | nanoGPT treinado do zero | `model.pt`, 3.27 MB | Nenhuma | MIT |

A v0.4.0 é uma release de código no GitHub. O servidor usa o checkpoint original do Nano,
baixado do Hugging Face com revisão fixada. Execute `just marola-gpt-ask` sem `--version`
para usar o Nano. As versões de adaptadores continuam disponíveis no Hugging Face.

Os tamanhos são dos arquivos de pesos mostrados no Hugging Face. A release 0.2.0 também
mantém os arquivos de `0.0.1` no repositório e baixa a base Inkling separadamente para uso.

## Arquitetura do marola-gpt

![Inferência com Mistral 5 Nano e fluxo de treino e publicação de adaptadores Muse Glimmer](docs/img/marola-gpt-architecture.svg)

### Escopo atual

![A CLI usa Nano por padrão, aceita adaptadores por seleção explícita e pode adicionar contexto do índice RAG](docs/img/marola-gpt-scope.svg)

### Próximos passos

![Roteiro para curar o corpus, medir o Nano, testar LoRA e comparar candidatos em avaliações externas](docs/img/marola-gpt-roadmap.svg)

A prioridade é medir se o adaptador melhora as respostas sobre o oceano em relação à base.
O roteiro propõe ampliar a cobertura em português, revisar precisão factual e segurança em
perguntas inéditas e reproduzir os resultados com um avaliador independente.
Veja a [avaliação local com Ocean Questions](docs/3-development_ocean-questions.md)
e a [proposta de avaliação externa](docs/3-development_external-eval.md).

#### Desempenho

- [ ] Medir p50, p95 e p99 de latência, tempo até o primeiro token e tokens por segundo em piabrota3.
- [ ] Comparar compilações com otimizações nativas de CPU ligadas e desligadas, usando a mesma versão CUDA.
- [ ] Medir efeitos da distribuição dos especialistas entre CPU e GPU sobre latência, RAM e VRAM.
- [ ] Comparar quantizações com Ocean Questions, conjunto separado e orçamento de memória fixo.
- [ ] Testar concorrência e batching sob carga e definir limites de fila e de latência.
- [ ] Medir inicialização a frio e requisições com cache quente em ensaios separados.

#### Deploy

- [ ] Empacotar o servidor de inferência em uma imagem reproduzível com versões e artefatos fixados.
- [ ] Automatizar a instalação em staging e validar driver, GPU, RAM, disco e checksum dos pesos.
- [ ] Executar o servidor como serviço com usuário dedicado, reinício controlado e encerramento gracioso.
- [ ] Incluir sondas de saúde e prontidão que só liberem tráfego após o carregamento do modelo.
- [ ] Testar um rollout gradual com rollback para a versão anterior do runtime e do checkpoint.
- [ ] Confirmar disponibilidade, custo de operação e licença do modelo para o uso público proposto.

#### Diagnóstico

- [ ] Propagar um identificador de requisição entre o proxy, a API e o servidor de inferência.
- [ ] Registrar versão do modelo, parâmetros de geração e códigos de erro em logs estruturados sem gravar prompts por padrão.
- [ ] Publicar métricas de latência, fila, erros, tokens, RAM e VRAM em um painel operacional.
- [ ] Configurar alertas para erro sustentado, fila saturada, falha de prontidão e pressão de memória.
- [ ] Fornecer um comando de diagnóstico que liste versões, GPU, driver e estado do servidor.
- [ ] Documentar procedimentos para falhas de CUDA, falta de memória, respostas vazias e timeouts.

#### Acesso público em marola.dev

- [ ] Testar o proxy HTTPS em staging e manter a porta do llama-server acessível apenas na rede privada.
- [ ] Validar tamanho e formato dos pedidos e limitar contexto, tokens, concorrência e tempo de execução.
- [ ] Aplicar limites por usuário ou cliente e verificar que excesso de tráfego é rejeitado sem acumular trabalho.
- [ ] Restringir rotas administrativas e credenciais do serviço a operadores autorizados.
- [ ] Definir retenção e exclusão de dados, com testes para impedir a exposição de segredos em logs e erros.
- [ ] Testar tentativas de abuso, conteúdo impróprio e injeção de instruções em prompts ou fontes recuperadas.
- [ ] Rodar testes de carga e segurança em staging antes da exposição pública, com critérios de aprovação registrados.
- [ ] Disponibilizar um controle para desativar o acesso público e validar o retorno ao serviço em um exercício de incidente.

## Building marola-GPT

O build usa o checkpoint `unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit`,
fixado por revisão em [`sea/muse_glimmer.py`](sea/muse_glimmer.py). O treino usa QLoRA
sobre a versão em `corpus.version` em lotes de um bloco de 128 tokens, ajusta as projeções
de atenção Q e V e mantém o adaptador com a menor perda de validação.

**Requisitos.** Linux x86-64, Python 3.11 ou 3.12, `just`, driver NVIDIA compatível com CUDA
e uma GPU com pelo menos 24 GB de VRAM, conforme o
[guia de treino da Unsloth](https://unsloth.ai/docs/models/muse-glimmer/train.md).
Reserve cerca de 22 GB de disco para o cache dos pesos. Verifique o driver com
`nvidia-smi -L` antes do build.

```bash
python3 -m venv .tmp/muse-glimmer-venv
bash sea/install-muse-glimmer.sh .tmp/muse-glimmer-venv/bin/python
export SEA_PYTHON="$PWD/.tmp/muse-glimmer-venv/bin/python"

just marola-gpt-train --device cuda --steps 10 --out sea/out-muse-glimmer-smoke
just marola-gpt-train --device cuda
just marola-gpt-package 0.3.0
```

O primeiro treino mede a execução de dez passos em um diretório próprio. O treino padrão pede
200 passos e pode encerrar antes por perda de validação. O pacote reúne adaptador, licença, card
e checksums em `sea/release/marola-gpt-0.3.0/`. Use uma versão nova para cada release.

### GitHub Actions

Abra **Actions → marola-gpt publish → Run workflow** em `main`. O workflow só tem disparo
manual. O job requer um runner com nome e label `piabrota3` no host `hoffmann-MS-7D89`.
O grupo de runners `marola-gpt` deve liberar apenas `marola-ml` e o workflow
`marola-dev/marola-ml/.github/workflows/marola-gpt-publish.yml@refs/heads/main`.
O job confere o nome do runner, o hostname e o driver NVIDIA antes do checkout.
Veja [como registrar o runner](docs/3-development.md#the-self-hosted-runner).

`dry_run` vem marcado e termina após conferir o pacote. Desmarque-o somente para publicar
em `h0ffmann/marola-gpt`, com um secret `HF_TOKEN` com escrita nesse repositório.
Para conferir o pacote localmente, rode `just marola-gpt-publish 0.3.0`. O upload local exige
`--yes`.

## Running marola-GPT

### Mistral 5 Nano em piabrota3

Use o [NemoChonk Nano 95B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
para perguntas sem um adaptador. O checkpoint de texto MXFP4 ocupa 53,38 GB em disco.
O servidor usa a RTX 4090 para parte do modelo e mantém os pesos dos especialistas na RAM.
O comando abaixo inicia com 4.096 tokens de contexto. Os pesos seguem a licença
[Mistral 5 Ecosystem Open-Weight](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE).

No Linux x86-64, `nix develop .#inference` coloca o `llama-server` com CUDA do
[llama.cpp b13584](https://github.com/ggml-org/llama.cpp/releases/tag/b13584) no PATH.
O pacote inclui o runtime CUDA 13.5 e usa o driver NVIDIA instalado no host.
No Ubuntu de piabrota3, o executável localiza a biblioteca do driver em
`/usr/lib/x86_64-linux-gnu`. Com a CLI do Hugging Face, baixe a revisão fixada:

```bash
nix develop .#inference
llama-server --version
model=$(hf download ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --revision f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b)
just marola-gpt-serve "$model"
```

Em outro terminal:

```bash
just marola-gpt-ask "O que causa as marés?" --tokens 256
```

#### Ocean Questions em piabrota3

A inferência foi testada na RTX 4090 de 24 GiB com 184 GiB de RAM. O processo
usou aproximadamente 6 GiB de VRAM e 51–52 GiB de memória residente. O teste
de texto usou quatro slots, decodificação gulosa e até 160 tokens por resposta.

| Configuração | Ocean Questions (22) | Dentro do corpus (10) | Geral (12) | Sem resposta final | Conjunto separado (8) |
|---|---:|---:|---:|---:|---:|
| Muse Glimmer sem adaptador | 77,3% | 53,3% | 97,2% | 2 | 95,8% |
| marola-gpt v0.3.0 | 78,8% | 53,3% | 100,0% | 3 | 75,0% |
| Muse Glimmer com adaptador QA experimental | 80,3% | 65,0% | 93,1% | 0 | 95,8% |
| Mistral 5 Nano, raciocínio baixo sem limite próprio | 34,1% | 20,0% | 45,8% | 13 | 75,0% |
| Mistral 5 Nano, até 48 tokens de raciocínio | 89,4% | 76,7% | 100,0% | 0 | 100,0% |

A cobertura mede a presença de palavras-chave na resposta final. Os resultados
usam as mesmas perguntas em ambos os modelos, com os respectivos templates
de chat. O conjunto separado tem oito perguntas.

O Nano foi medido novamente com a compilação Nix do llama.cpp b13584 e CUDA
13.5 Update 1. As comparações abaixo mostram a compilação anterior com CUDA
13.0 → a compilação Nix, usando o mesmo driver NVIDIA 595.112.07. O tempo
exclui o carregamento dos pesos e o aquecimento. A taxa soma os tokens de
todas as respostas, incluindo o raciocínio, por segundo de execução.

| Conjunto | Limite de raciocínio | Cobertura | Tempo total | Tokens/s | Sem resposta final |
|---|---|---:|---:|---:|---:|
| Ocean Questions (22) | 48 tokens | 89,4% → 91,7% | 82,6 s → 262,9 s | 30,6 → 9,9 | 0 → 0 |
| Conjunto separado (8) | 48 tokens | 100,0% → 100,0% | 29,1 s → 94,9 s | 30,5 → 9,0 | 0 → 0 |
| Ocean Questions (22) | Sem limite próprio | 34,1% → 33,3% | 103,7 s → 337,1 s | 31,9 → 9,9 | 13 → 11 |
| Conjunto separado (8) | Sem limite próprio | 75,0% → 79,2% | 34,9 s → 116,2 s | 32,6 → 9,9 | 1 → 1 |

A compilação anterior habilitava as otimizações nativas da CPU, desabilitadas na
compilação Nix. Como a execução deixa os especialistas na CPU, a comparação
mede o desempenho das duas compilações completas.

### Adaptadores publicados e locais

Os adaptadores e o fluxo QLoRA usam a arquitetura da base indicada no respectivo
checkpoint. A receita de treino e publicação deste repositório usa Muse Glimmer.
A [receita de LoRA disponível para o Nano](https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/mistralai/NemoChonk-Nano-95B-A7B-Preview)
documenta quatro GPUs GB300.

Para rodar o adaptador Muse Glimmer, use o ambiente CUDA da seção de build.
O primeiro uso de uma release baixa e verifica o adaptador, baixa a revisão fixada da base
e guarda os pesos no cache do Hugging Face.

```bash
just marola-gpt-sample "A água-viva" --device cuda
just marola-gpt-ask "A água-viva" --version 0.3.0 --device cuda
```

Passe `--version X.Y.Z` para uma release publicada ou `--repo h0ffmann/marola-gpt`
para a tag mais recente. `sample` usa o adaptador do último build local em `sea/out-marola-gpt/`.
A release 0.2.0 usa Inkling 2 Mini. Para executá-la, use [`sea/install-inkling.sh`](sea/install-inkling.sh)
em um venv separado e aponte `SEA_PYTHON` para seu Python.
As releases Tucano da série 0.1.x usam [`sea/requirements.txt`](sea/requirements.txt) e
também rodam com `--device cpu`.

Para incluir trechos do corpus na entrada, crie o índice com o Ollama e o embedder
`nomic-embed-text` (veja [RAG](docs/3-development_rag.md)).

```bash
just rag-index
just marola-gpt-ask "O que é uma corrente de retorno?" --rag-store .tmp/rag.sqlite
```

## O resto do marola-ml

O Python offline por trás do marola, de antes do marola-gpt. Nada disso roda quando o app
responde uma pergunta.

- [`dspy/`](https://github.com/marola-dev/marola-ml/tree/main/dspy): a compilação dos prompts. O
  workflow `compile prompt` roda num modelo do Ollama dentro do job e abre um PR no app com os dois
  arquivos compilados ([como rodar](docs/3-development_prompt-compile.md)).
- [`finetune/`](https://github.com/marola-dev/marola-ml/tree/main/finetune): o caminho antigo, um
  fine-tune do Llama 3.2 (Tier 1, um Modelfile; Tier 2, QLoRA SFT e DPO) que gera o
  `marola-llama3.2` que o app usa hoje. [A página dele](docs/3-development_finetune.md) diz que
  foi substituído para o modelo próprio do marola; uma MIP do umbrella decide o fim dele.
- [`docs/benchmarks/`](https://github.com/marola-dev/marola-ml/blob/main/docs/benchmarks/2026-09-05.md):
  as rodadas de benchmark guardadas. `scripts/benchmark_gate.py` reprova uma rodada nova que fique
  mais de 0,05 abaixo da melhor delas, ou abaixo do prompt simples
  ([o doc do gate](docs/3-development_benchmark-gate.md)).
- `Dockerfile.local`: o Ollama com o `marola-llama3.2` já no store, publicado como
  `ghcr.io/marola-dev/marola-ml:local` quando passa no gate (`docker-local.yml`).
- O caminho do Llama não tem mais workflow de publicação: o `marola-sea-publish.yml` foi trocado
  pelo `marola-gpt-publish.yml` em 14 de outubro de 2026. `just finetune-publish` ainda sobe à
  mão.

```bash
nix develop
just quality            # todos os gates do CI, com o fork check e os self-tests do marola-gpt
just finetune-dataset   # o conjunto de treino do caminho Llama, a partir dos recursos e do corpus fixados
just benchmark          # o --benchmark da imagem do app fixada, no seu Ollama, e depois o gate
```

## Mapa do repositório

```
sea/             o marola-gpt: corpus, treino QLoRA sobre o Muse Glimmer, release, upload, ask
sea/nanogpt/     o nanoGPT de Andrej Karpathy, o código da 0.0.x, conferido por sea/fork_check.py
rag/             o corpus indexado e consultável: JSON, SQLite, FTS5, o conjunto dourado
dspy/            a compilação dos prompts que o app reproduz
finetune/        o caminho Llama 3.2: Modelfile, QLoRA + DPO, datasets, merge e export
scripts/         o gate de benchmark, os fetches fixados e ferramentas de release
docs/            design, bibliotecas, desenvolvimento, ADRs e as rodadas de benchmark guardadas
```

Para entender o marola-gpt, leia nesta ordem; cada script diz para que serve nas primeiras
linhas e tem um `--self-test` que roda só com a biblioteca padrão:

| Passo | Arquivo | O que se aprende |
|---|---|---|
| 1 | `sea/corpus.py`, `sea/prepare_corpus.py` | quais notas entram, com que tag e que sha256, e o texto de treino |
| 2 | `sea/finetune_tucano.py` | a base fixada, o LoRA, o dispositivo, a paciência e a perda de validação |
| 3 | `sea/ask.py`, `rag/` | como o adaptador continua um texto, e como os trechos chegam até ele |
| 4 | `sea/package.py`, `sea/publish_hf.py` | o que uma release leva, e o upload que não tem volta |

`just quality` roda todos os gates do CI, os self-tests incluídos, sem GPU e sem baixar os pesos.

## Dados e pesos fora do git

O corpus, os recursos do app e os datasets de treino ficam em `.tmp/` e `finetune/data/`; os
adaptadores, checkpoints e releases, em `sea/out-*/`, `sea/release/` e `finetune/out/`. O
`.gitignore` recusa também, em qualquer pasta, os formatos de pesos, arrays e pacotes (`*.pt`,
`*.safetensors`, `*.gguf`, `*.npy`, `*.tar.gz` e afins), para um checkpoint perdido não entrar
num commit. O git guarda o que é pequeno e se revisa: código, configurações, as rodadas de
benchmark e os checksums. Uma release vai para o Hugging Face.

## Contratos

Releases fixadas, nunca a árvore de outro repositório: a imagem do app (`marola-image`), o tarball
de recursos do app (`resources.version`) e o corpus (`corpus.version`). `just corpus-fetch` e
`just resources-fetch` desempacotam os dois últimos em `.tmp/`. Os prompts compilados voltam para
o app como PR; o marola-gpt vai para o Hugging Face, e a base dele é fixada por revisão em
`sea/muse_glimmer.py`. A tabela completa, com o que fixa cada um, está no
[AGENTS.md](https://github.com/marola-dev/marola-ml/blob/main/AGENTS.md#what-it-consumes-and-produces-mip-0070-54).

## Documentação

- [Design](docs/1-design.md): os quatro trabalhos, nenhum no caminho de uma requisição, e o mapa
  dos módulos.
- [Bibliotecas](docs/2-libraries.md): cada biblioteca, modelo e ferramenta fixada, e por quê.
- [Desenvolvimento](docs/3-development.md): ambiente, GPU, o runner self-hosted, CI, secrets,
  custo e quem pode rodar o quê, publicação, as versões fixadas.
- [A compilação de prompts](docs/3-development_prompt-compile.md),
  [o fine-tune](docs/3-development_finetune.md),
  [o gate de benchmark](docs/3-development_benchmark-gate.md),
  [o RAG](docs/3-development_rag.md): cada trabalho e como rodar.
- [Avaliação externa](docs/3-development_external-eval.md): os modelos e benchmarks que o marola
  pede a um avaliador externo, e as condições que todo avaliador segue.
- [Qual base para o marola-gpt no host de 4090](docs/4-research_marola-gpt-base-model.md): SLM,
  MML e LLM, os candidatos de 2026 e a recomendação para o MIP-0092.
- Decisões: [ADR 0001](docs/adr/0001-marola-sea-from-nanogpt.md), o fork do nanoGPT;
  [ADR 0002](docs/adr/0002-marolagpt-and-the-restricted-licence.md), a cadeia do modelo (a parte da
  licença foi substituída); [ADR 0003](docs/adr/0003-mit-again-and-the-name-marola-gpt.md), MIT de
  novo e o nome marola-gpt; [ADR 0004](docs/adr/0004-marola-gpt-sobre-tucano.md), o marola-gpt
  sobre o Tucano-2b4.
- [Documentação da API](https://docs.marola.dev/5-Repos/marola-ml/api-docs/python/): pdoc de
  `finetune/` e `scripts/`, gerado no branch `api-docs` pelo job `api-docs` do `ci.yml` a cada push
  em main.
- [AGENTS.md](AGENTS.md): as regras para agentes que trabalham aqui.

## Revisão do Gemini

Peça o revisor `marola-dev/gemini` num pull request (barra lateral → Reviewers, ou
`gh pr edit <N> --add-reviewer marola-dev/gemini`). O `marola-gemini-bot` publica uma revisão com
no máximo 10 comentários inline marcados `[high]`/`[medium]`/`[low]` e depois envia um commit com
as correções de que tem certeza, quando `python3 -m compileall -q finetune scripts dspy` passa.
Peça de novo depois de novos commits para uma revisão nova. Ele só roda quando chamado, revisa PRs
de fork sem enviar commits para eles e nunca mexe em `.github/`. O
`.github/workflows/gemini.yml` chama o workflow
[`gemini-review`](https://github.com/marola-dev/marola-devkit/blob/main/docs/4-reference_workflows.md#gemini-review)
do devkit.

## Créditos

- **Meta** pelo Muse Glimmer 1.5 e **Unsloth** pelo checkpoint de 4 bits.
- **Thinking Machines Lab** pelo Inkling 2 Mini usado na release 0.2.0.
- **Nicholas Kluge Corrêa, Aniket Sen, Sophia Falk e Shiza Fatimah**, pelo Tucano (Apache-2.0),
  a base do marola-gpt na série 0.1.x
  ([doi:10.1016/j.patter.2025.101325](https://doi.org/10.1016/j.patter.2025.101325)).
- **Andrej Karpathy**, pelo nanoGPT (MIT), o código que treinou o marola-gpt 0.0.x.
- **Fabio Akita** ([@akitaonrails](https://github.com/akitaonrails)), cujo
  [microgpt](https://github.com/akitaonrails/microgpt) deu ao marola a ideia de um GPT treinado do
  zero numa máquina só, medido com honestidade. Nenhum código dele está aqui: no dia do fork ele
  não tinha licença ([marola-site#146](https://github.com/marola-dev/marola-site/issues/146)).
  O mapa do repositório com ordem de leitura e os pesos barrados no `.gitignore` em qualquer pasta
  seguem a organização que ele deu ao microgpt em 14 de outubro de 2026; as ideias, não o texto.
- O layout desta página segue o do
  [marola-research](https://github.com/marola-dev/marola-research). O desenho no topo é original,
  feito para este repositório.

## Licença

**O código é MIT** ([`LICENSE`](LICENSE), Copyright (c) 2026 marola.dev): qualquer pessoa pode
usar, mudar e distribuir, mantendo o aviso. O código em `sea/nanogpt/` é de Andrej Karpathy, sob a
própria licença MIT do nanoGPT (`sea/nanogpt/LICENSE`, Copyright (c) 2022 Andrej Karpathy).

**Os adaptadores do marola-gpt são Apache-2.0** a partir da série 0.1.x.
Cada release leva a licença e o model card identifica a base e os autores. As releases
0.0.x, treinadas do zero, continuam MIT.

O [`REUSE.toml`](REUSE.toml) diz a licença e o titular de cada arquivo, como no
[umbrella](https://github.com/marola-dev/marola) e nos repositórios da
[ouroboric-dev](https://github.com/ouroboric-dev), sem cabeçalho por arquivo; o
[`LICENSES/`](LICENSES) tem os textos, e o CI roda `reuse lint`. Os pesos não entram no
repositório. O texto da licença Apache-2.0 acompanha as releases de adaptadores. O checkpoint Nano
usa a [licença Mistral 5 Ecosystem Open-Weight](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE).

De 14 de outubro de 2026 até a volta ao MIT
([ADR 0003](docs/adr/0003-mit-again-and-the-name-marola-gpt.md)), o `main` teve uma licença
restrita; nenhuma release saiu sob ela.

## Histórico do fork

A história deste repositório tem quatro partes.

1. **Do marola.** O marola-ml saiu do [umbrella](https://github.com/marola-dev/marola)
   (MIP-0070), com o histórico filtrado para estes arquivos: a compilação de prompts, o gate de
   benchmark e um modelo com fine-tune a partir do Llama 3.2 (`finetune/`).
2. **O fork do nanoGPT, 14 de outubro de 2026.** O código do
   [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) no commit
   `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` foi copiado sem mudança para `sea/nanogpt/`, sob a
   licença MIT dele (Copyright (c) 2022 Andrej Karpathy, mantido em `sea/nanogpt/LICENSE`). Cada
   arquivo copiado diz isso nas primeiras linhas, e o [`sea/FORK.tsv`](sea/FORK.tsv) registra o
   que cada um era no original. Com ele saiu o marola-gpt 0.0.1.
3. **Do marola de novo, por cima.** No mesmo dia, o modelo ganhou o nome marola-gpt. O
   repositório teve por pouco tempo uma licença restrita e voltou ao MIT antes de qualquer release
   ([ADR 0003](docs/adr/0003-mit-again-and-the-name-marola-gpt.md)).
4. **Sobre o Tucano, 15 de outubro de 2026.** O marola-gpt passou a ser um adaptador LoRA sobre o
   Tucano-2b4 ([ADR 0004](docs/adr/0004-marola-gpt-sobre-tucano.md), #67). O `sea/nanogpt/` fica
   como o código da 0.0.x.
