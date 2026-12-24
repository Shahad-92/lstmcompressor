# Учебный проект, посвященный сжатию текста при помощи авторегрессионной модели

## Описание работы 
Данный проект реализует сжатие текста с использованием LSTM модели и адаптивного арифметического кодирования (ААК). 
В папке ./data/ находится текстовый файл enwik5 для сжатия, являющийся первыми 10^5 байтами enwiki-20060303-pages-articles.xml.

Kодировщик использует LSTM для вычисления вектора вероятностей следующего символа на основе предыдущих. Фактическое значение символа далее кодируется с помощью ААК. Затем веса модели обновляются. Это повторяется для всех символов файла.

Во время декодирования происходит симметричный процесс, декодирование с помощью ААК, предсказание символа при помощи LSTM, обновление модели и т.д.
Декодер работает симметрично, поэтому нет необходимости передавать параметры модели.

В качестве ААК используется реализация из https://github.com/nayuki/Reference-arithmetic-coding 

Параметры бейзлайна:
| Версия   | Исходный размер, байты | Размер после сжатия, байты | Коэффициент сжатия | Затраченное время, с |

| Baseline | 100000                 | 33326                      | 3.02               | 156                   |


## Описание задания к лабораторной работе
Улучшить код так, чтобы он:
- обеспечивал **улучшение коэффициента сжатия на 10%** при **росте временных затрат не более чем на 50%**. 

Можно улучшать следующие модули:
- Предобработка: замена слова из предварительно созданного словаря уникальным кодом, использование идеи из Byte-Pair Encoding токенизации и т.д.;
- Нейронная сеть: использование другой архитектуры (GRU, Transformer и др.), другой функции активации, изменениями связей между слоями и т.д.;
- Арифметический кодер: можно учесть возможную память источника, использовать другую оценку вероятностей и т.д.

Требования к реализации:
- Результаты должны быть продемонстрированы на enwik5 из папки ./data/;
- Восстановленый после сжатия файл должен полностью совпадать с оригинальным;
- В результатах приложить таблицу выше, обновив значения базового решения для вашего устройства и добавив строчку с улучшенным решением.
- Измерения времени кодирования и декодирования базовой и предложенной версии должны быть выполнены на одном и том же устройстве. 
- Алгоритм должен быть разработан при допущении, что не известно какого типа файл будет сжиматься (то есть все возможные гиперпараметры, полученные предобработкой входного файла, должны быть помещены в битовый поток)

На почту eabelyaev@itmo.ru прислать отчёт в виде презентации в pdf формате, который включает в себя:
- ФИО студента, номер группы.
- Описание предложенной модификации и результаты.
- Отчёт должен содержать объяснение за счёт чего получилось улучшить базовую архитектуру.
- Ссылку на репозиторий с исходным кодом проекта и инструкцию по запуску.

## Литература
Подробнее про принцип работы можно прочитать в https://bellard.org/nncp/nncp.pdf или https://arxiv.org/pdf/2407.07723 (здесь тот же принцип, но в качестве модели используется LLM и кроме текста сжимают другие типы данных)

## Results (Shahad Thamear)

Both versions were run one after the other on the same computer (CPU), with compression and decompression. The decompressed file matches the original in both cases (MD5 check).

| Версия   | Исходный размер, байты | Размер после сжатия, байты | Коэффициент сжатия | Затраченное время, с |
|----------|------------------------|----------------------------|--------------------|----------------------|
| Baseline | 100000                 | 33400                      | 2.9940             | 190.22               |
| Improved | 100000                 | 26572                      | 3.7634             | 227.07               |

The compression ratio is 25.7% higher (at least 10% was required) and the time is 19.4% longer (at most 50% was allowed).

### What was changed

The improved version is `main_ensemble4.py`. It keeps the idea of the baseline (a network predicts the next symbol, the arithmetic coder writes it, everything is trained online) and changes four things:

1. **Neural cache.** Every coded symbol is stored together with the LSTM output vector that predicted it. To predict the next symbol, the current vector is compared with all stored vectors of all 128 streams, and similar past situations vote for the symbol that came after them. The cache's prediction is mixed with the networks' prediction by a learned gate. The idea comes from Grave et al., "Improving Neural Language Models with a Continuous Cache" (ICLR 2017).
2. **Match bonuses inside the cache.** The attention gives extra learned weight to stored situations where the last 1, 2, 3, 4, 6, 8, 12, 16, 24 or 32 symbols are exactly the same, where the current word starts with the same letters, and where the previous word is the same too. Newer entries can also count more.
3. **Two smaller networks.** An LSTM with 256 units (the baseline has 768) and a GRU with 128 units both read the last 8 symbols, and a gate mixes them by how confident each one is. The LSTM's hidden state is also fixed: in the baseline each window of 13 symbols starts from a state that has already read those symbols.
4. **Capital conversion.** Before coding, every capital letter is replaced by a flag byte and the small letter, so "The" and "the" look the same to the cache. The flag is the first byte value that does not appear in the file. It is the only value taken from the input, and it is stored in the header (1 byte).

The arithmetic coder is not changed.

### Why it compresses better

The baseline network gets only 782 training steps for the whole file (128 streams of 782 symbols), so it learns slowly. Text repeats a lot, though: words, phrases and wiki markup come back again and again, also across streams. The cache can use a repeated pattern the first time it comes back, without waiting for training.

Some numbers from the experiments:

- Training the LSTM through the cache matters: without it the cache gives +2.3% instead of +8.5%.
- One cache shared by all streams is much better than one cache per stream (30,779 vs 32,781 bytes).
- With the cache doing the long-term memory, smaller networks work better and faster (768 to 256 units).
- LSTM + GRU helps because the two make different mistakes. Two LSTMs gave nothing.
- Adding the classic context-mixing models (`main.py`) on top of this version improves it by only 0.4%, so the cache already covers what they add.

### Step by step

Every file adds something to the one before it. All rows come from full runs in one session on the same computer.

| File | What it adds | Size, bytes | Ratio | Gain | Time, s |
|------|--------------|-------------|-------|------|---------|
| main_baseline.py | original code | 33400 | 2.9940 | - | 190.22 |
| main_tbptt.py | fixed LSTM hidden state | 32987 | 3.0315 | +1.3% | 228.22 |
| main_cache.py | neural cache, LSTM 512 | 30008 | 3.3324 | +11.3% | 196.41 |
| main_cache2.py | exact matches, recency, LSTM 256 | 28085 | 3.5606 | +18.9% | 172.88 |
| main_ensemble.py | GRU next to the LSTM | 27859 | 3.5895 | +19.9% | 209.73 |
| main_ensemble3.py | word matches, order 8 | 27228 | 3.6727 | +22.7% | 214.27 |
| main_ensemble4.py | capital conversion, long matches | 26572 | 3.7634 | +25.7% | 227.07 |

For comparison, `main.py` (LSTM + context-mixing models) gives 28613 bytes, ratio 3.4949 (+16.7%), 199.16 s.

### How to run

```
pip install -r requirements.txt
python main_baseline.py     # baseline
python main_ensemble4.py    # improved version
```

Each run compresses `data/enwik5`, decompresses it, checks MD5 and writes the ratio and time to `results.json`. The other files run the same way.

### Files

- `main_ensemble4.py` - improved version
- `main_tbptt.py`, `main_cache.py`, `main_cache2.py`, `main_ensemble.py`, `main_ensemble3.py` - the steps in between
- `main.py` - LSTM + context-mixing models, for comparison
- `main_baseline.py` - original baseline
- `ArithmeticCoder.py` - arithmetic coder, unchanged
- `baseline_results.txt`, `improved_results.txt` - measurements
- `report.pdf` - report (presentation)
