# Selected target genes

`selected_genes.xlsx` contains the exact ordered target-gene panels used by the archived MolDGR configurations. It is provided for Supplementary Data and reproducibility.

| Sheet | Dataset | Genes |
| --- | --- | ---: |
| PCW | Developing human heart | 250 |
| Her2ST | HER2-positive breast cancer | 250 |
| ST-Net | Breast cancer | 250 |
| SCC | Cutaneous squamous cell carcinoma (internal dataset key: `skin`) | 250 |

Each sheet has two columns:

- **Output Index (0-based):** the model's gene-output column, from 0 to 249. Index `i` corresponds to expression/prediction column `i` for that dataset; it appears on Excel row `i + 2` because row 1 is the header.
- **Gene Symbol:** the original gene label, copied verbatim. Names, capitalization, indices and order have not been changed or reselected.

The source panels provide no separate **Gene ID** field, so that column is omitted. No identifiers or updated gene symbols have been inferred. Each dataset has its own panel; an index need not represent the same gene across datasets.

The panels were extracted from the `Selected_genes` sheet of `Reviewer9_reproducibility_tables.xlsx` and checked against the original ordered gene arrays, archived gene-list CSVs and the corresponding 250-output model configurations. All four sheets pass checks for exactly 250 genes, indices 0–249 in their original order, no duplicate indices, no duplicate gene labels and no missing records. The saved workbook was reopened and all 1,000 entries were checked again.

The workbook contains exactly the four sheets above, with frozen headers, filters and consistent formatting. No original experimental data, gene panels or model configurations were modified.
