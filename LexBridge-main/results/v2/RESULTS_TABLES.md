# LexBridge v2 — result tables (auto-generated)

## Corpus analytics

- **judgments**: 2945
- **section_mentions**: 24645
- **mentions_with_explicit_act**: 17561
- **mentions_without_act_pct**: 28.74
- **unlabelled_mentions_whose_number_exists_in_both_IPC_and_BNS_pct**: 80.05
- **section_numbers_in_both_IPC_and_BNS**: 353
- **of_which_mean_a_different_offence**: 346
- **docs_with_any_unlabelled_mention_pct**: 56.54

## Code resolution — setting `one` (test n=2174)

| system | n | accuracy | macro_f1 | acc_collision_numbers | acc_new_codes | unresolved_rate | seconds_per_call |
|---|---|---|---|---|---|---|---|
| date_only | 2174 | 0.7489 | 0.3346 | 0.9018 | 0.7861 | 0.0 |  |
| rules_lexbridge_v1 | 2174 | 0.8703 | 0.7548 | 0.8681 | 0.8762 | 0.0005 |  |
| ml_resolver_v2 | 2174 | 0.9798 | 0.8787 | 0.977 | 0.9815 | 0.0 |  |
| phi3_zero_shot (subset) | 150 | 0.4867 | 0.3698 | 0.567 | 0.6119 | 0.0 | 1.86 |
| ml_resolver_v2 (same subset) | 150 | 0.9867 | 0.9791 | 0.9897 | 0.9851 | 0.0 |  |
| rules_lexbridge_v1 (same subset) | 150 | 0.8467 | 0.815 | 0.8454 | 0.806 | 0.0 |  |

## Code resolution — setting `hard` (test n=2174)

| system | n | accuracy | macro_f1 | acc_collision_numbers | acc_new_codes | unresolved_rate | seconds_per_call |
|---|---|---|---|---|---|---|---|
| date_only | 2174 | 0.7489 | 0.3346 | 0.9018 | 0.7861 | 0.0 |  |
| rules_lexbridge_v1 | 2174 | 0.8707 | 0.7561 | 0.8666 | 0.8762 | 0.0014 |  |
| ml_resolver_v2 | 2174 | 0.9816 | 0.8801 | 0.9801 | 0.9859 | 0.0 |  |
| phi3_zero_shot (subset) | 150 | 0.5067 | 0.3868 | 0.6082 | 0.6716 | 0.0 | 0.49 |
| ml_resolver_v2 (same subset) | 150 | 0.9867 | 0.9791 | 0.9897 | 0.9851 | 0.0 |  |
| rules_lexbridge_v1 (same subset) | 150 | 0.84 | 0.8129 | 0.8351 | 0.806 | 0.0067 |  |

## Statute identification (facts → offence; 126 labels, test docs 487)

| system | n | P@1 | R@5 | MRR | nonexistent_section_rate | outside_label_space_rate | s_per_call |
|---|---|---|---|---|---|---|---|
| bm25 | 487 | 0.1068 | 0.0953 | 0.2068 |  |  |  |
| dense_minilm | 487 | 0.1211 | 0.1223 | 0.233 |  |  |  |
| tfidf_lr | 487 | 0.5175 | 0.4085 | 0.6236 |  |  |  |
| dense_ft_crosscode | 487 | 0.2341 | 0.1894 | 0.3631 |  |  |  |
| ensemble_v2 | 487 | 0.4559 | 0.3421 | 0.58 |  |  |  |
| phi3_zero_shot (subset) | 100 | 0.22 | 0.134 | 0.2902 | 0.0873 | 0.3188 | 3.63 |
| phi3_from_candidates (subset) | 100 | 0.44 | 0.3473 | 0.5301 | 0.0 |  | 5.13 |
| ensemble_v2 (same subset) | 100 | 0.43 | 0.3276 | 0.5456 | 0.0 |  |  |

### Cross-era: train on IPC-era only, test on BNS-era

| system | n | P@1 | R@5 | MRR |
|---|---|---|---|---|
| tfidf_lr | 226 | 0.4646 | 0.1916 | 0.5712 |
| dense_ft_crosscode | 226 | 0.2566 | 0.135 | 0.3905 |
| bm25 | 226 | 0.0973 | 0.0735 | 0.2265 |

### BNS section text → IPC counterpart (held-out mapping rows, n=91)

| system | Acc@1 | MRR |
|---|---|---|
| bm25 | 0.6154 | 0.6948 |
| minilm | 0.5824 | 0.6869 |
| minilm_ft_crosscode | 0.6154 | 0.6975 |

## Cross-code precedent retrieval (BNS-era queries 226 → IPC-era corpus 1099)

| system | P@5 | nDCG@5 | collision@5 |
|---|---|---|---|
| number_match (naive: same section numbers, act ignored) | 0.2 | 0.2052 | 0.1619 |
| bm25_raw_text | 0.2009 | 0.2015 | 0.0 |
| bm25_masked | 0.1956 | 0.1975 | 0.0 |
| dense_minilm | 0.123 | 0.1233 | 0.0 |
| dense_ft_crosscode | 0.177 | 0.1863 | 0.0018 |
| v2_facts_only: predicted offence filter + dense_ft | 0.2903 | 0.2984 | 0.0027 |
| v2_with_citations: resolved+mapped ids + dense_ft | 0.9239 | 1.0 | 0.0 |

## End to end: message → sections + act + old⇄new mapping

| system | messages | gold_refs | detection_recall | act_accuracy | mapping_accuracy | hallucinated_or_invalid_rate | seconds_per_message |
|---|---|---|---|---|---|---|---|
| phi3_zero_shot | 150 | 272 | 0.5221 | 0.2904 | 0.0415 | 0.375 | 0.0 |
| phi3_+_mapping_table_RAG (reviewer baseline) | 150 | 272 | 0.7794 | 0.3162 | 0.4197 | 0.0815 | 7.513 |
| rules_lexbridge_v1_+_table | 150 | 272 | 0.9632 | 0.8493 | 0.8705 | 0.0185 | 0.001 |
| lexbridge_v2 | 150 | 272 | 0.9632 | 0.9265 | 0.9326 | 0.0 | 0.003 |

### old-era judgments

| system | messages | act_accuracy | mapping_accuracy | hallucinated_or_invalid_rate |
|---|---|---|---|---|
| phi3_zero_shot | 74 | 0.5299 | 0.0673 | 0.3496 |
| phi3_+_mapping_table_RAG (reviewer baseline) | 74 | 0.5896 | 0.7212 | 0.0881 |
| rules_lexbridge_v1_+_table | 74 | 0.9104 | 0.9231 | 0.0 |
| lexbridge_v2 | 74 | 0.9179 | 0.9231 | 0.0 |

### new-era judgments

| system | messages | act_accuracy | mapping_accuracy | hallucinated_or_invalid_rate |
|---|---|---|---|---|
| phi3_zero_shot | 75 | 0.0588 | 0.0112 | 0.4017 |
| phi3_+_mapping_table_RAG (reviewer baseline) | 75 | 0.0515 | 0.0674 | 0.075 |
| rules_lexbridge_v1_+_table | 75 | 0.8015 | 0.809 | 0.0216 |
| lexbridge_v2 | 75 | 0.9338 | 0.9438 | 0.0 |
