# Cisco Firewall Dashboard

A single-file, filterable dashboard for the Cisco Secure Firewall portfolio, with an independent-test head to head that shows where Cisco beats Palo Alto Networks and Fortinet.

Open `index.html` in any browser. No build step, no server, no dependencies beyond two Google Fonts (the page falls back to system fonts if they are blocked).

## What is on the page

- **KPI row**: the headline numbers (600 Gbps FW + IPS in 2RU, 105 M sessions, 16-node clustering, 2.8× protected throughput and 34% lower three-year cost versus the PA-5220, 800 billion Talos events per day).
- **Portfolio explorer**: 25 platforms (200, 1200, 3100, 4200 and 6100 Series, Threat Defense Virtual tiers, ISA3000, Multicloud Defense, Hypershield). Filter by segment, form factor, capability, minimum FW + IPS throughput and free text. Two charts (series ranges and a per-model throughput ladder) and a card or sortable table view all follow the same filters.
- **Head to head**: tabs for Cisco vs both, vs Palo Alto Networks, vs Fortinet. Miercom's Secure Firewall 3110 vs PA-5220 results as small multiples (services off vs on), the three-year TCO comparison, and a dimension-by-dimension scorecard with a Cisco edge on every row.
- **Validation badges and sources**: Miercom, Forrester, SE Labs, SoftwareReviews and Gartner, plus a numbered source list.

## Data sources

| Data | Source |
| --- | --- |
| Model specifications | Cisco Secure Firewall Hardware Portfolio comparison matrix, P0225170520, August 2026 |
| Head-to-head performance and TCO | Miercom report DR220622G, Secure Firewall 3110 vs Palo Alto Networks PA-5220, October 2022 |
| Virtual and ISA3000 throughput | Cisco Threat Defense Virtual and ISA3000 data sheets |
| Threat-intelligence volume, application counts, multi-instance, Policy Analyzer rows | Vendor-published figures and documentation cited in the page footer |

All data lives in the `PRODUCTS`, `MIERCOM`, `DIMENSIONS` and `BADGES` constants at the top of the script in `index.html`. Edit those to add a model or a row.

## Hosting it

- GitHub Pages: Settings, Pages, deploy from the branch root. The page is static, so it serves as is.
- Any static host or an intranet share works the same way.
- Published copy (private to the owner until shared from the page's Share menu): https://claude.ai/artifact/JcFkAjEnSMLSp1GHWwCFbh
