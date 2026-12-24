# Asystent prawa polskiego (RAG + lokalne LLM, wielodziedzinowy)

> **English summary.** A local, multi-domain question-answering assistant for Polish law: retrieval-augmented
> generation (RAG) over the official statute texts from the Sejm's ELI API (35 domains, 48 acts, with version
> history so you can ask "as of date X"), a domain router, and Polish/multilingual LLMs run locally (Qwen3.8-27B via
> LM Studio recommended; Bielik 11B on Apple Silicon/MLX or NVIDIA/CUDA, and Gemma as lighter modes). Documentation
> and the development log (`PROGRESS.md`) are in Polish. **Not legal advice**: contents have not been verified
> by a lawyer; always check the cited articles at the source. Code: Apache-2.0; model weights and training data are
> not distributed here (see "Licencje składników i źródła danych" at the end of this file).
> Successor of the single-domain HR/payroll assistant: https://github.com/marduk112/RAG-LoRA---kadry-i-place

Lokalny (offline po pierwszym pobraniu) asystent odpowiadający na pytania
z zakresu polskiego prawa, bez wysyłania niczego do chmury. Zalecany tryb to
Qwen3.8-27B w LM Studio; lżejsze tryby to Gemma (LM Studio) i Bielik 11B
(Apple Silicon/MLX albo NVIDIA/CUDA).

Ten projekt to rozwinięcie wcześniejszego, jednodziedzinowego asystenta
kadrowo-płacowego ([RAG-LoRA---kadry-i-place](https://github.com/marduk112/RAG-LoRA---kadry-i-place))
na **wiele dziedzin prawa jednocześnie**, budowanych
i mierzonych osobno. Architektura RAG, parsowanie PDF-ów z ELI API i cały
pipeline pochodzą z tamtego projektu — zmienił się sposób, w jaki wybiera
się, które ustawy wchodzą w skład bazy (patrz ["Dziedziny prawa"](#dziedziny-prawa)).

Krótki opis, co ten projekt robi i jak (dla kogoś, kto widzi go pierwszy raz):
[JAK_TO_DZIALA.md](JAK_TO_DZIALA.md).

Dziennik decyzji i znalezisk (co, dlaczego i jakie pułapki po drodze)
jest w [PROGRESS.md](PROGRESS.md). Ten plik to skrócona instrukcja "jak
tego używać".

## Stan projektu (2026-12-05)

**35 dziedzin, 48 aktów prawnych** ([lista](#dziedziny-prawa)), pobieranych z oficjalnego ELI API Sejmu, z historią wersji
dla odpowiedzi „na dany dzień". Każda dziedzina ma własny indeks RAG. **Bielik 11B (domyślnie
v3.1 8-bit od Kroku 118) działa na samej bazie, bez adapterów LoRA:** 4 adaptery z destylacji
Qwena (`konsumenckie`, `budowlane`, `cywilne`, `mieszkaniowe`) są trenowane na v3.0 i z v3.1 się
nie ładują, a Krok 122 pokazał, że nic nie tracimy (adapter produkcyjny vs v3.1 bez adaptera: 18:20,
p = 0,87, poważne błędy 20 vs 18; `konsumenckie` osobno, tylko 16 pytań: 2:3, błędy 3:3). Nowy adapter dla v3.1 (kadry, Krok 121)
też nie dał zysku, więc **nie rozwijamy dalej tego przepisu destylacji**. Pomiary
(PROGRESS.md, Kroki 73, 78, 79, 88, 112, 121, 122) pokazują, że adaptery nie dają mierzalnej
przewagi nad bazą z pełnymi ustępami artykułów, więc **o jakości odpowiedzi decyduje przede
wszystkim wyszukiwanie (RAG)**, nie fine-tuning. Ile daje każda jego warstwa:
[pomiar](#co-daje-każda-warstwa-pomiar).

**Czego ten projekt NIE gwarantuje (ważne przed użyciem):**
- To narzędzie pomocnicze, **nie porada prawna**. Dane nie zostały zweryfikowane przez
  specjalistę (patrz też zastrzeżenie w [DZIEDZINY.md](DZIEDZINY.md)).
- **Model 11B potrafi popełnić błąd „cytat przepisu, wniosek poza jego zakresem"** (np.
  rozciągnąć zwolnienie z opłaty z pacjenta na jego bliskich -- Krok 91). Wygląda to na
  ograniczenie pojemności modelu: nie ustąpiło po fine-tuningu (Kroki 15-16) ani po zmianie
  promptu (Krok 30), a Qwen 27B radzi sobie z tym wyraźnie lepiej bez żadnego dostrajania
  (Kroki 32, 38). **Rekomendowanym trybem
  odpowiedzi jest `scripts/chat_lmstudio.py` z Qwen3.8-27B w LM Studio** (Krok 113): wolniejszy
  (kilka minut na odpowiedź, ok. 30 GB pamięci), ale w pomiarach na 8 dziedzinach (Kroki 106, 109, 112;
  sędzia = Qwen, więc wynik zawyżony) wygrywał z Bielikiem bez adaptera w ok. 88% par (Bielik w ok. 1%)
  i z produkcyjnymi adapterami 52:0 (12 remisów); poważne błędy merytoryczne: Qwen 1, Bielik ok. 67.
  Dwa lekkie tryby (Krok 117):
  - **Gemma-4-26B-A4B** w LM Studio (`chat_lmstudio.py`, MoE, 3,8B aktywnych parametrów; ok. 17-20 s na odpowiedź
    w 4/8-bit, 16-28 GB): wobec Qwena 27B 50:0 (17 remisów), poważne błędy 12 (Qwen 0; Bielik v3.0: 40);
    bateria odpowiedzi 33/34 OK + ten sam znany problem co Qwen (Kroki 115-117). Gęsty wariant 31B ma 5 poważnych
    błędów, ale jest 5-7 razy wolniejszy (96-128 s).
  - **Bielik** (`chat.py`, MLX): lekki, w pełni polski tryb. **Ostrzeżenie: jego odpowiedzi są wyraźnie słabsze** niż
    Qwena i Gemmy -- w naszych pomiarach (sędzia = Qwen, bez weryfikacji prawnika) 40 poważnych błędów na 76 pytań
    (v3.1 8-bit: 34), dużo odpowiedzi urwanych przy limicie 500 tokenów (od Kroku 118 domyślnie 1000), a adaptery
    nie poprawiają tego względem bazy ani Qwena (Kroki 112, 121, 122; Gemma-26B-A4B wygrywa z Bielikiem 30:7). Traktuj jego odpowiedzi jako wstępne i sprawdzaj cytowane przepisy.
- **Ostrzeżenie o cytatach (Krok 149) łapie tylko część błędów.** Wszystkie skrypty czatu dopisują `[UWAGA: ...]`,
  gdy odpowiedź przywołuje numer artykułu, którego nie było w wyszukanych fragmentach (ani jako odesłanie w ich
  treści). Brak ostrzeżenia NIE znaczy, że odpowiedź jest poprawna: nie wykrywa zdań dopisanych bez numeru
  artykułu, błędnych wniosków z właściwego przepisu ani tego samego numeru w innej ustawie; z wyliczanki
  „art. 12 i 13” sprawdza tylko pierwszy. Pojawia się też, gdy model sam pisze, że danego przepisu nie dostał.
- **Wyszukiwanie ma znane luki** -- np. bardzo potoczne pytania mogą trafić poza właściwy
  przepis; bateria regresyjna (`scripts/check_expand_query_regressions.py`, 193 przypadki;
  ostatni pełny przebieg, Krok 135, na 192 przypadkach: 189 OK i 3 znane problemy zostawione świadomie; przypadek
  dodany później, w Kroku 146, sprawdzony osobno) pilnuje stanu, ale nie gwarantuje pełnego pokrycia.
- **Zmiany z datą wejścia w życie** -- Sejm trzyma w PDF-ie brzmienie dotychczasowe i nowe (także po
  wejściu zmiany w życie). Parser czyta datę z adnotacji na marginesie i zapisuje oba brzmienia z okresem
  obowiązywania, więc wyszukiwanie samo przełącza się w tym dniu (Krok 164). Zmiany bez czytelnej daty
  („z dniem określonym w komunikacie”, urwane albo brakujące adnotacje) zostają przy brzmieniu
  dotychczasowym, także jeśli nowe już obowiązuje.
- **Jakość danych źródłowych** zależy od PDF-ów Kancelarii Sejmu (parser koryguje indeksy
  górne, załączniki, nawiasy zmian, mojibake starych czcionek; okna historii z zepsutym
  skanem OCR są pomijane przez bramkę jakości). Nowe wersje PDF-ów potrafią zmienić format -- po każdym odświeżeniu danych
  uruchom `scripts/check_acts_freshness.py` i baterię regresyjną.

## Przykładowa sesja

Prawdziwy wynik jednego uruchomienia zalecanej ścieżki (2026-12-05, Qwen3.8-27B w LM Studio + router Basal,
ok. 3 minuty na 64 GB RAM):

```text
$ python scripts/chat_lmstudio.py --domain auto --prompt "Czy gmina może pobrać opłatę reklamową za szyld?"
[INFO] Router: podatki_lokalne (pewność 0.88)
[INFO] LM Studio: http://localhost:1234/v1, model=qwen/qwen3.8-27b
[INFO] Ładowanie indeksu RAG (dziedzina: podatki_lokalne)...
```

Fragment odpowiedzi (skrócony):

> **Nie – gmina nie może pobrać opłaty reklamowej za szyld**, pod warunkiem że szyld jest zgodny z zasadami
> i warunkami sytuowania obiektów małej architektury, tablic reklamowych i urządzeń reklamowych oraz ogrodzeń.
>
> **Art. 17a ust. 5 pkt 2 ustawy o podatkach i opłatach lokalnych** stanowi wprost: „Opłaty reklamowej nie
> pobiera się jeżeli tablice reklamowe lub urządzenia reklamowe, o których mowa w ust. 2: […] 2) stanowią
> szyld, o ile jest on zgodny z zasadami i warunkami sytuowania […]”
>
> (…) Jeśli szyld **nie** spełnia zasad i warunków sytuowania określonych w miejscowym planie
> zagospodarowania przestrzennego (lub w decyzji o warunkach zabudowy, jeśli planu nie ma) (…)

**Dlaczego trzeba sprawdzać źródło:** cytat i wniosek główny zgadzają się z art. 17a, ale ostatnie zdanie o
planie miejscowym i decyzji o warunkach zabudowy **nie wynika z tego przepisu** -- model dopisał je od siebie.
Odpowiedź pominęła też art. 17a ust. 2 (opłatę można pobierać tylko tam, gdzie obowiązują takie zasady
sytuowania). Nie weryfikował jej prawnik.

## Jak to działa

Dwa niezależne mechanizmy działają razem, celowo:

1. **RAG (retrieval-augmented generation)** — pytanie użytkownika jest
   embedowane i porównywane z bazą artykułów pobranych ustaw. Najtrafniejsze
   fragmenty trafiają jako kontekst do modelu. To źródło **faktów** —
   aktualnych, źródłowych tekstów przepisów.
2. **Lokalny model językowy** (zalecany Qwen3.8-27B; tryby lekkie: Gemma, Bielik od SpeakLeash)
   pisze odpowiedź na podstawie tych fragmentów. Pierwotnie projekt opierał się na Bieliku z adapterem **LoRA**;
   adapter miał uczyć **stylu** (zwięzłe odpowiedzi z cytowaniem
   artykułu, przyznawanie się do niewiedzy). Pomiary pokazały jednak, że poza 4
   dziedzinami (patrz „Stan projektu") adapter nie poprawia wyników względem
   samej bazy, więc domyślnie działa baza + RAG; tę część opisu zachowano jako
   kontekst historyczny.

Testy w tym projekcie (pierwsza dziedzina: kadry/płace, patrz PROGRESS.md) pokazały,
że sam doduczony model bez kontekstu RAG nie jest wystarczająco
niezawodny w precyzyjnych progach liczbowych i przy pytaniach spoza
wytrenowanego zakresu potrafi pewnie zmyślać fakty — stąd oba mechanizmy
naraz, nie tylko fine-tuning.

**Wyszukiwanie RAG ma trzy dodatkowe etapy** (dodane przy kolejnych
pilotażach, gdzie samo podobieństwo kosinusowe nie wystarczało):
1. **Reranking** (`rag_search.py`, domyślnie włączony, `--no-rerank` do
   wyłączenia) — cross-encoder (`sdadas/polish-reranker-base-ranknet`)
   ocenia precyzyjniej top-30 kandydatów z etapu kosinusowego, bo samo
   podobieństwo bi-encodera potrafi przegrać ogólny, trafny przepis
   niszowym, leksykalnie bliższym artykułem z innej ustawy.
2. **Rozszerzanie zapytania** (`chat*.py`, domyślnie włączone,
   `--no-expand-query` do wyłączenia) — jedno dodatkowe, krótkie
   wywołanie modelu przeformułowuje potoczne pytanie na język formalny,
   zbliżony do ustaw (np. "zakupy prywatne" -> "wydatki niezwiązane z
   prowadzoną działalnością gospodarczą"), zanim trafi do wyszukiwania —
   naprawia przypadki, w których potoczne sformułowanie w ogóle nie
   trafiało we właściwy artykuł, nawet po rerankingu. Od Kroku 21 to
   wywołanie zawsze używa BAZOWEGO modelu (LoRA wyłączana na czas tego
   jednego wywołania, `chat.py::set_lora_enabled`) -- domenowy adapter,
   mimo odmiennego promptu systemowego każącego mu nie cytować przepisów,
   i tak "przeciekał" swój wyuczony nawyk cytowania do tego wywołania,
   czasem podstawiając pod poprawny numer artykułu treść zupełnie innego
   przepisu (patrz PROGRESS.md, Krok 21).
3. **Fuzja rang (RRF)** (`rag_search.py::fuse_rankings`, domyślnie
   włączona, `--no-fuse` do wyłączenia) — reranker sam w sobie ma
   odwrotną wadę do bi-encodera: potrafi spychać krótki, ogólny/
   fundamentalny przepis mimo bardzo wysokiego podobieństwa
   kosinusowego, gdy w tym samym temacie jest gęsty klaster podobnie
   sformułowanych przepisów szczegółowych (patrz [DZIEDZINY.md](DZIEDZINY.md)
   -- `cywilne`/`karne`). RRF łączy pozycję kandydata w obu rankingach
   (kosinus + reranker) zamiast ufać tylko jednemu z nich — naprawia to
   bez arbitralnej wagi ani heurystyki opartej na długości tekstu.

Reranking i fuzja pomagają na etapie OCENIANIA kandydatów; rozszerzanie
zapytania pomaga na etapie ZNAJDOWANIA ich — to inny problem (luka
słownikowa potoczny/formalny język), więc obie naprawy działają
niezależnie i czasem wchodzą w interakcję (patrz [DZIEDZINY.md](DZIEDZINY.md)).

### Co daje każda warstwa (pomiar)

Dwa zestawy pytań, każde z oczekiwanym artykułem; dziedzina podana ręcznie (bez routera), rozszerzenia
zapytań: Qwen3.8-27B. **Bateria** to 193 pytania, pod które wyszukiwarka była rozwijana. **Świeże** to 40
pytań napisanych później przez osobnego agenta, który nie widział repo. „W top-8” to artykuły, które model
dostałby w kontekście.

| wyszukiwanie | bateria: w top-8 | bateria: na 1. miejscu | świeże: w top-8 | świeże: na 1. miejscu |
|---|---|---|---|---|
| sam kosinus | 156 (81%) | 92 (48%) | 31 (78%) | 15 (38%) |
| + reranker | 169 (88%) | 117 (61%) | 29 (72%) | 17 (42%) |
| + reranker + RRF | 169 (88%) | 116 (60%) | 32 (80%) | 19 (48%) |
| rozszerzenie, sam kosinus | 182 (94%) | 124 (64%) | 34 (85%) | 22 (55%) |
| rozszerzenie + reranker | 178 (92%) | 130 (67%) | 35 (88%) | 24 (60%) |
| **rozszerzenie + reranker + RRF (domyślnie)** | **187 (97%)** | **135 (70%)** | **36 (90%)** | **27 (68%)** |

- Pełny pipeline wygrywa z samym kosinusem w obu zestawach, ale na świeżych pytaniach trafia do top-8
  w 90%, nie w 97%.
- Do top-8 najwięcej dokłada rozszerzanie zapytania.
- Sam reranker bez rozszerzenia na świeżych pytaniach **pogarsza** top-8 (31 -> 29), choć na baterii dawał
  +13: bateria zawyżała jego zysk. Na świeżych pytaniach pomaga głównie w kolejności.

**Zastrzeżenia:** 40 pytań to mała próba (różnice o 1-2 pytania to szum). Świeże pytania i przypisanie
artykułów zrobiły modele AI (nie użytkownicy i nie prawnik), jedno losowanie rozszerzeń. Zestaw został
zamrożony w commicie przed pomiarem; od teraz jest już „widziany”.
Po odświeżeniu ustaw z 2026-12-13 liczby w top-8 się nie zmieniły; „na 1. miejscu” dla pełnego pipeline'u
na baterii spadło ze 135 na 132. Powtórzenie:
`scripts/eval_retrieval_ablation.py expand`, potem `rank` (świeże: `--cases data/fresh_questions_cases.json`
z osobnymi `--expansions` i `--out`).

## Dziedziny prawa

Zamiast jednego indeksu na całe polskie prawo, każda dziedzina ma **własny indeks RAG** z historią wersji
(`--include-history`, więc działa też `--as-of`/`/data`). Lista aktów z podziałem na dziedziny jest w
[`data/acts_config.json`](data/acts_config.json) (jeden akt może należeć do kilku dziedzin). Szczegóły i znane
usterki poszczególnych dziedzin: [DZIEDZINY.md](DZIEDZINY.md).

| dziedzina | akty | przypadki w baterii |
|---|---|---|
| `kadry_i_place` | Kodeks pracy, ubezpieczenia społeczne, płaca minimalna, zasiłki, PIT, PPK, rynek pracy | 1 |
| `podatkowe` | PIT, Ordynacja podatkowa, VAT, podatek od spadków i darowizn | 17 |
| `administracyjne` | KPA | 1 |
| `cywilne` | Kodeks cywilny, prawa konsumenta | 9 |
| `rodzinne` | Kodeks rodzinny i opiekuńczy | 1 |
| `karne` | Kodeks karny | 2 |
| `gospodarcze` | Kodeks spółek handlowych | 4 |
| `budowlane` | Prawo budowlane | 2 |
| `autorskie` | Prawo autorskie | 1 |
| `wlasnosc_przemyslowa` | Prawo własności przemysłowej | 1 |
| `ochrona_danych` | ustawa o ochronie danych osobowych | 2 |
| `zamowienia_publiczne` | Prawo zamówień publicznych | 1 |
| `ochrona_srodowiska` | Prawo ochrony środowiska | 1 |
| `ruch_drogowy` | Prawo o ruchu drogowym | 2 |
| `upadlosciowe` | Prawo upadłościowe, Prawo restrukturyzacyjne | 2 |
| `lotnicze` | Prawo lotnicze | 1 |
| `geologia_i_gornictwo` | Prawo geologiczne i górnicze | 1 |
| `wodne` | Prawo wodne | 2 |
| `mieszkaniowe` | ochrona praw lokatorów, własność lokali | 1 |
| `energetyczne` | Prawo energetyczne | 2 |
| `telekomunikacyjne` | Prawo komunikacji elektronicznej (+ uchylone Prawo telekomunikacyjne w historii) | 2 |
| `konsumenckie` | ustawa o prawach konsumenta | 5 |
| `kredyt_konsumencki` | ustawa o kredycie konsumenckim | 4 |
| `wykroczenia` | Kodeks wykroczeń, Kodeks postępowania w sprawach o wykroczenia | 12 |
| `postepowanie_cywilne` | Kodeks postępowania cywilnego | 8 |
| `postepowanie_karne` | Kodeks postępowania karnego | 8 |
| `prawa_pacjenta` | ustawa o prawach pacjenta i Rzeczniku Praw Pacjenta | 9 |
| `pcc` | ustawa o podatku od czynności cywilnoprawnych | 7 |
| `cit` | ustawa o podatku dochodowym od osób prawnych | 10 |
| `podatki_lokalne` | ustawa o podatkach i opłatach lokalnych | 11 |
| `ubezpieczenia_obowiazkowe` | ustawa o ubezpieczeniach obowiązkowych, UFG i PBUK | 10 |
| `prawo_bankowe` | ustawa Prawo bankowe | 12 |
| `cudzoziemcy` | ustawa o cudzoziemcach | 13 |
| `prawo_przedsiebiorcow` | Prawo przedsiębiorców, ustawa o CEIDG | 14 |
| `rachunkowosc` | ustawa o rachunkowości | 14 |

„Przypadki w baterii” to pytania ze znanym artykułem sprawdzające samo wyszukiwanie (nie pełne odpowiedzi).
Treści żadnej dziedziny nie zweryfikował specjalista z danej branży.

**Jak dodać nową dziedzinę (sprawdzona recepta, ok. 1 h):** zweryfikuj akt w ELI (uwaga na
sąsiedni numer „Przepisy wprowadzające"), dopisz wpis do `data/acts_config.json` i opis do
`prompt.DOMAIN_DESCRIPTIONS`, pobierz (`download_acts.py`, `download_acts_history.py`),
zbuduj indeks (`build_rag_index.py --domain D --include-history`), dopisz przypadki do
`data/expand_query_reference_cases.json` (artykuły sprawdzone po treści) i uruchom
`check_expand_query_regressions.py --domain D`. Adaptera nie trzeba -- baza wystarcza.

## Wymagania

Wspólne dla wszystkich wariantów:
- Python 3.12

Zależnie od wybranej ścieżki:

| Wariant | Platforma | Dodatkowe wymagania |
|---|---|---|
| `chat.py` (MLX) | macOS + Apple Silicon | Konto HF z zaakceptowaną licencją Bielika |
| `chat_cuda.py` (CUDA) | Linux/Windows + karta NVIDIA | Sterowniki CUDA, `torch` z obsługą CUDA, konto HF z licencją Bielika (v3.1 jest "gated": wymaga zalogowania i akceptacji); domyślnie Bielik v3.1 4-bit bez adaptera (Krok 124) |
| `chat_lmstudio.py` (LM Studio) | dowolna | [LM Studio](https://lmstudio.ai/) z załadowanym modelem -- nie wymaga konta HF (bez LoRA -- format GGUF nie wspiera adapterów) |

Reszta projektu (`download_acts.py`, `build_rag_index.py`, `rag_search.py`,
`check_acts_freshness.py`) to czysty Python + `sentence-transformers`/
`requests`/`pypdf` — platformowo niezależne.

Konto Hugging Face z zaakceptowaną licencją modelu (dotyczy wariantów
MLX i CUDA):
- [`speakleash/Bielik-11B-v3.1-Instruct`](https://huggingface.co/speakleash/Bielik-11B-v3.1-Instruct) (model odpowiedzi w `chat.py` i `chat_cuda.py`)
- [`speakleash/Bielik-11B-v3.0-Instruct`](https://huggingface.co/speakleash/Bielik-11B-v3.0-Instruct) (ekspansja zapytań w `chat.py`; potrzebny też do starych adapterów)
- [`speakleash/Bielik-4.5B-v3.0-Instruct`](https://huggingface.co/speakleash/Bielik-4.5B-v3.0-Instruct) (szybszy wariant, opcjonalny)

Tryb zalecany (Qwen w LM Studio, `chat_lmstudio.py`) nie wymaga konta HF. Routera Basal (`--domain auto`)
nie ma na PyPI pod tą nazwą (`pip install basal` zainstaluje INNY pakiet) -- instaluj z GitHuba:
`pip install https://github.com/rkinas/basal/archive/refs/tags/v2.4.1.tar.gz mlx-lm` (macOS; model
`Remek/basal-2.0-4.5B-MLX-8bit` pobiera się sam przy pierwszym `basal-serve`). Router wybiera tylko spośród
dziedzin ze zbudowanym indeksem RAG i potrzebuje co najmniej dwóch.

Pamięć: `chat.py` z domyślnymi modelami (v3.1 8-bit + v3.0 do ekspansji) zajmował w szczycie ok. 20 GB
(jeden pomiar, Krok 145).

## Instalacja

```bash
python3.12 -m venv .venv

# macOS + Apple Silicon (MLX) -- wariant domyślny:
.venv/bin/pip install -r requirements.txt

# Linux/Windows + NVIDIA (CUDA):
# .venv/bin/pip install -r requirements-common.txt -r requirements-cuda.txt

# Tylko RAG + LM Studio (dowolna platforma, bez MLX/CUDA):
# .venv/bin/pip install -r requirements-common.txt

.venv/bin/hf auth login  # pomiń, jeśli używasz tylko chat_lmstudio.py
```

## Szybki start (bez modelu językowego)

Najkrótsza droga, żeby zobaczyć działanie samego wyszukiwania w ustawach (sprawdzona na świeżym
klonie, bez GPU, bez konta Hugging Face; pierwsze uruchomienie pobiera ok. 1,5 GB modeli
embeddingów i rerankera `sdadas/*`):

```bash
.venv/bin/pip install -r requirements-common.txt
.venv/bin/python scripts/download_acts.py --domain cudzoziemcy
.venv/bin/python scripts/build_rag_index.py --domain cudzoziemcy
.venv/bin/python scripts/rag_search.py --domain cudzoziemcy "Kiedy cudzoziemiec może dostać zezwolenie na pobyt stały?"
```

Odpowiedzi generowane przez model: patrz "Użycie" (zalecany Qwen w LM Studio) i "Odtworzenie pipeline'u".

## Odtworzenie pipeline'u od zera

`models/`, `adapters/`, `data/raw/` i `data/processed/` są celowo
niecommitowane (w pełni odtwarzalne, patrz `.gitignore`; wyjątek:
`data/raw/*_meta.json`, potrzebne przez `check_acts_freshness.py` w CI).

```bash
# 1. Pobranie aktów prawnych z ELI API Sejmu -> data/raw/, data/processed/
.venv/bin/python scripts/download_acts.py                    # wszystkie dziedziny
.venv/bin/python scripts/download_acts.py --domain podatkowe  # tylko jedna dziedzina

# 2. Zbudowanie indeksu RAG -- OSOBNO na dziedzinę
.venv/bin/python scripts/build_rag_index.py --domain kadry_i_place
.venv/bin/python scripts/build_rag_index.py --domain podatkowe

# 2b. [opcjonalnie] Historyczne wersje ustaw -> odpowiadanie "na dany dzień
# w przeszłości" (--as-of / /data w chat.py)
.venv/bin/python scripts/download_acts_history.py --domain kadry_i_place
.venv/bin/python scripts/build_rag_index.py --domain kadry_i_place --include-history

# Wydajność (Krok 63): download_acts*.py parsują PDF-y równolegle w osobnych
# procesach -- liczba dobierana automatycznie do rdzeni i WOLNEJ pamięci
# (~3 GB na proces), nadpisywana przez --workers N (1 = sekwencyjnie);
# pobieranie z API Sejmu zostaje sekwencyjne. build_rag_index.py trzyma
# trwały cache embeddingów (data/processed/embedding_cache.sqlite) i liczy
# tylko fragmenty nowe albo o zmienionej treści (wynik identyczny z pełnym
# przeliczeniem); --no-cache wymusza liczenie wszystkiego od nowa,
# --seed-cache-from-index zasila cache z już zbudowanego indeksu.

# 2c. [opcjonalnie, tylko kadry_i_place] Coroczne rozporządzenia z konkretnymi
# kwotami (minimalne wynagrodzenie, limit ZUS, przeciętne wynagrodzenie GUS)
.venv/bin/python scripts/download_wage_regulations.py
.venv/bin/python scripts/download_zus_limit_regulations.py
.venv/bin/python scripts/download_avg_wage_regulations.py

# 3. [macOS/MLX] Pobranie i konwersja Bielika do MLX -> models/
#    (a) model ODPOWIEDZI chat.py: v3.1, 8-bit
.venv/bin/hf download speakleash/Bielik-11B-v3.1-Instruct
.venv/bin/mlx_lm.convert \
  --hf-path speakleash/Bielik-11B-v3.1-Instruct \
  --mlx-path models/Bielik-11B-v3.1-Instruct-mlx-8bit \
  -q --q-bits 8
#    (b) model EKSPANSJI zapytań chat.py: v3.0, 4-bit
.venv/bin/hf download speakleash/Bielik-11B-v3.0-Instruct
.venv/bin/mlx_lm.convert \
  --hf-path speakleash/Bielik-11B-v3.0-Instruct \
  --mlx-path models/Bielik-11B-v3.0-Instruct-mlx \
  -q

# 4. [opcjonalne, historyczne] Fine-tuning LoRA na własnym zbiorze {train,valid}.jsonl (format `messages`);
#    zbiory treningowe z eksperymentów nie są częścią tego repo, a adaptery nie dały zysku (patrz "Stan projektu")
.venv/bin/mlx_lm.lora \
  --model models/Bielik-11B-v3.0-Instruct-mlx \
  --train \
  --data <katalog_z_train_i_valid_jsonl> \
  --batch-size 2 \
  --iters 100 \
  --mask-prompt \
  --adapter-path adapters/bielik11b-podatkowe-lora
```

## Użycie

```bash
# REKOMENDOWANE (Krok 113): Qwen3.8-27B w LM Studio + automatyczny wybór dziedziny (router Basal).
# `chat_lmstudio.py` dla modeli Qwen sam ustawia --max-tokens 3000 i --reasoning-effort low (Krok 110).
lms load qwen/qwen3.8-27b --context-length 24576 -y && lms server start      # `lms load` NIE startuje serwera API
basal-serve --model Remek/basal-2.0-4.5B-MLX-8bit --mode mlx --port 8000     # router dziedzin (Krok 99-103)
.venv/bin/python scripts/chat_lmstudio.py --domain auto --prompt "Czy gmina może pobrać opłatę reklamową za szyld?"
# `--domain auto` działa tylko z --prompt; w trybie interaktywnym podaj --domain <dziedzina>.
# Uwaga: razem z Qwenem w LM Studio trzymaj tylko Basala (nie ładuj dodatkowo Bielika) i patrz na wolną pamięć (Krok 107).

# Lekki tryb 1 (Krok 117): Gemma-4-26B-A4B w LM Studio -- szybka (ok. 20 s), myślenie wyłączone
# (warianty 4-bit/8-bit mają to samo id modelu: ładuj po kluczu z własnym --identifier i sprawdź `lms ps`):
lms unload --all && lms load gemma-4-26b-a4b-it-mlx@8bit --identifier gemma26-8bit --context-length 24576 -y && lms server start
.venv/bin/python scripts/chat_lmstudio.py --model gemma26-8bit --domain kadry_i_place --max-tokens 3000 \
  --template-kwargs '{"enable_thinking": false}' --prompt "Ile dni urlopu przysługuje po 10 latach pracy?"

# Lekki tryb 2: Bielik (MLX) -- słabsza jakość (patrz ostrzeżenie wyżej), tryb interaktywny, dziedzina domyślna (kadry_i_place)
.venv/bin/python scripts/chat.py

# Wybór dziedziny -- dobiera indeks RAG
.venv/bin/python scripts/chat.py --domain podatkowe

# Pojedyncze pytanie
.venv/bin/python scripts/chat.py --domain podatkowe --prompt "Kiedy przedawnia się zobowiązanie podatkowe?"

# Dla porównania: bez LoRA (sam bazowy model + RAG)
.venv/bin/python scripts/chat.py --domain podatkowe --no-adapter
```

Reszta zachowań: kontekst rozmowy (`/nowy`), upload PDF (`/plik`), stan
prawny na dany dzień (`/data`, `--as-of`). Opis mechanizmów jest w sekcji
„Jak to działa" i w PROGRESS.md.

## Licencje składników i źródła danych

Kod tego repo: Apache-2.0 (plik `LICENSE`). Modeli i wag tu **nie dystrybuujemy** -- pobierasz je sam
z Hugging Face. Licencje poniżej wg kart modeli na HF (odczyt 2026-11-14); to nie jest porada prawna,
przed użyciem komercyjnym sprawdź aktualne warunki.

| składnik | rola | licencja wg HF |
|---|---|---|
| `speakleash/Bielik-11B-v3.1-Instruct` (także v3.0) | tryb "lekki" (lokalnie, MLX/CUDA) | Apache-2.0; repo "gated" -- wymaga zalogowania i akceptacji na HF |
| `Qwen/Qwen3.8-27B` | zalecany model odpowiedzi (LM Studio) | Apache-2.0 |
| `google/gemma-4-26B-A4B-it` | drugi tryb "lekki" | Apache-2.0 |
| `sdadas/mmlw-retrieval-roberta-large` | embeddingi RAG | Apache-2.0 |
| `sdadas/polish-reranker-base-ranknet` | reranker | Apache-2.0 |
| `Remek/basal-2.0-4.5B-MLX-8bit` | router dziedzin | Apache-2.0 |

**Dane prawne:** teksty aktów pochodzą z publicznego API ELI Sejmu (`https://api.sejm.gov.pl/eli`). Akty
normatywne nie są przedmiotem prawa autorskiego (art. 4 pkt 1 ustawy o prawie autorskim i prawach
pokrewnych). Dokumentacja `api.sejm.gov.pl` nie zawiera (w momencie sprawdzenia, 2026-11-15) własnego
regulaminu; dane sektora publicznego podlegają ustawie o otwartych danych i ponownym wykorzystywaniu
informacji sektora publicznego (Dz.U. 2021 poz. 1641). Źródło: Kancelaria Sejmu (ISAP / ELI). Skrypty
pobierania stronicują zapytania i działają sekwencyjnie, żeby nie przeciążać serwerów -- zachowaj to przy
własnym użyciu. Projekt jest nieoficjalny i nie ma związku z Kancelarią Sejmu; pobrane teksty mogą być
nieaktualne (sprawdzaj w ISAP).

**Odpowiedzi systemu nie są poradą prawną.** Treść dziedzin nie została zweryfikowana przez prawnika;
zawsze sprawdzaj cytowane artykuły w źródle (`source_url`).
