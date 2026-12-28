# open-food-facts-ndjson-extractor

Extract a clean **NDJSON** demo catalog from the Open Food Facts (OFF) JSONL export.

This repository contains **code only**. It does **not** ship Open Food Facts data or any derived dataset.

More context and rationale: [From messy product feeds to demo-ready e-commerce data](https://alexmarquardt.com/elastic/ecommerce-demo-data/)

## What this produces

This tool transforms raw, complex Open Food Facts data into a flattened, search-ready **NDJSON** format. 

### Schema Overview

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | string | GTIN-13 barcode (padded). |
| `title` | string | Product name (English). |
| `brand` | list | The product's brands, one value per brand, in Open Food Facts order (the first is the main brand): its comma-separated `brands` split on commas, a lone company legal form (`Inc.`, `LLC`, `Ltd` ...) kept with the brand before it, casing kept as written. See [One value per brand](#one-value-per-brand). |
| `description` | string | The product's own prose: its title, then the source text (`generic_name_<lang>`, else `ingredients_text_<lang>`), capped at 600 characters. **No attributes** — see [Why the description carries no attributes](#why-the-description-carries-no-attributes). |
| `price` | float | Synthetic, deterministic price for e-commerce simulation. |
| `currency` | string | Currency code (default: USD). |
| `image_url` | string | Computed primary product image URL. |
| `taxonomy_tags` | list | Cleaned, flat list of the product's own category tags, de-duplicated, **validated against the taxonomy** (see [Tags that are not taxonomy categories](#tags-that-are-not-taxonomy-categories)) and rendered with the taxonomy's display name for `--lang` — the **same** label the matching `category_path` segment carries, so the two fields can be joined on string. At most 20 values, and never at the expense of a node on the product's own `category_path` (see [How long the flat list is](#how-long-the-flat-list-is)). |
| `category_path` | list | **Hierarchical** category addresses — the union of the cumulative `/`-joined prefixes of **every** position the product sits at (e.g. `["Snacks", "Snacks/Salty snacks", "Snacks/Salty snacks/Crisps"]`), reconstructed from the Open Food Facts category taxonomy graph. The source taxonomy is a DAG, so a product is often reachable by several breadcrumbs; see [Several addresses per product](#several-addresses-per-product). Powers breadcrumb-style, drill-down category facets. |
| `category_path_primary` | list | The **one** address the product page leads with, as its own cumulative chain — always a prefix of `category_path`. A renderer showing "one address plus *also categorized as …*" reads this for the first half and the rest of `category_path` for the second. |
| `attrs` | object | **Flattened Dictionary** of key-value attributes (e.g., Nutri-Score, Energy). Most values are strings; the six attributes read from an Open Food Facts list — `Labels`, `Allergens`, `Ingredients analysis`, `Dietary restrictions`, `Country tags`, `Country names` — are **lists of values** (see [Multi-valued attributes](#multi-valued-attributes)). |
| `attr_keys` | list | List of all keys available in `attrs` for faceting. |
| `dietary_restrictions` | list | Extracted dietary tags (e.g., vegan, vegetarian), derived from `labels_tags` + `ingredients_analysis_tags`, positive-only. |
| `labels` | list | `attrs["Labels"]` as its own field — the product's Open Food Facts label tags (`organic`, `no-gluten`, `fair-trade`, …). |
| `allergens` | list | `attrs["Allergens"]` as its own field. |
| `countries` | string | `attrs["Countries"]` as its own field — free-text prose, not a list; see [Multi-valued attributes](#multi-valued-attributes). |
| `ingredients_analysis` | list | `attrs["Ingredients analysis"]` as its own field (`palm-oil-free`, `vegan`, `vegetarian-status-unknown`, …). |
| `nutri_score` | string | `attrs["Nutri-Score"]` as its own field. **Data only** — see [Per-fact fields](#per-fact-fields). |
| `eco_score` | string | `attrs["Eco-Score"]` as its own field. **Data only.** |
| `nova_group` | string | `attrs["NOVA group"]` as its own field. **Data only.** |

The last seven are **written only for a product that carries the attribute**. An
absent field means Open Food Facts has no such value for that product; the writer
never emits `""` or `[]` to stand for "nothing", because an empty string indexes
as a real (empty) keyword and an empty list claims the source was read and found
empty. This is the same rule `attrs` itself follows.

## Why this tool is necessary

The raw data from Open Food Facts is incredibly detailed but also complex, containing hundreds of fields, nested objects, and language-specific keys. This makes it difficult to use directly in many applications, especially search and recommendation engines that expect a simple, flat document structure.

This script transforms the raw data into a clean, consistent, and search-ready format. It performs several key operations:

*   **Selects a primary language:** It extracts titles and descriptions from a complex, multi-language structure into single `title` and `description` fields.
*   **Constructs a reliable image URL:** It navigates nested image metadata to build a single, high-quality `image_url`.
*   **Keeps the description to the product's own prose:** `description` is the title plus the source text, and nothing else. The facts worth reaching exactly are fields of their own instead (see [Per-fact fields](#per-fact-fields)).
*   **Generates a synthetic price:** It creates a deterministic, plausible price to enable e-commerce simulations.
*   **Flattens the structure:** It extracts key attributes into a simple key-value `attrs` object, keeping list-valued attributes as lists so each value stays exactly matchable (see [Multi-valued attributes](#multi-valued-attributes)).
*   **Reconstructs a category hierarchy:** It resolves the product's categories against the Open Food Facts category taxonomy graph to emit clean cumulative breadcrumbs — `category_path_primary`, the one address the product leads with, and `category_path`, the union over every address the source DAG puts it at (see [Category hierarchy](#category-hierarchy)).

### Before: Raw Open Food Facts Data Example

A single product can have over 500 fields. Key information like the product name or image URL is buried in nested objects and requires logic to extract.

```json
{
  "_id": "0008127000019",
  "pnns_groups_2": "Fats",
  "labels_old": "",
  "ingredients_from_palm_oil_tags": [],
  "brands": "Athena Imports",
  "code": "0008127000019",
  "editors_tags": [
    "aleene",
    "clockwerx",
    "ecoscore-impact-estimator",
    "kiliweb",
    "usda-ndb-import",
    "yuka.sY2b0xO6T85zoF3NwEKvlkBmTtT-iz2cKD3tvnWnxIyJDIfrfuxX2KLROas",
    "yuka.sY2b0xO6T85zoF3NwEKvlnAfXOTz-RmeOxLgh3egzemsPJb1YepV7aSnHas"
  ],
  "packaging_materials_tags": [],
  "ingredients_sweeteners_n": 0,
  "generic_name": "",
  "categories_properties": {
    "agribalyse_food_code:en": "17270",
    "ciqual_food_code:en": "17270",
    "agribalyse_proxy_food_code:en": "17270"
  },
  "nutriscore_2021_tags": [
    "c"
  ],
  "languages_tags": [
    "en:english",
    "en:1"
  ],
  "link": "",
  "purchase_places": "",
  "ingredients_with_unspecified_percent_sum": 100,
  "ingredients_with_specified_percent_n": 0,
  "origin_en": "",
  "nutriscore_version": "2023",
  "...": "hundreds of additional fields omitted"
}
```

### After: Cleaned NDJSON for Search Example

The output is a clean, flat JSON object, ready to be indexed into a search engine like Elasticsearch or OpenSearch.

```json
{
  "id": "0008127000019",
  "title": "Extra virgin olive oil",
  "brand": ["Athena Imports"],
  "description": "Extra virgin olive oil. Extra virgin olive oil",
  "image_url": "https://images.openfoodfacts.org/images/products/000/812/700/0019/front_en.5.400.jpg",
  "price": 14.29,
  "margin": 22,
  "popularity": 0,
  "currency": "USD",
  "taxonomy_tags": [
    "Plant-based foods and beverages",
    "Plant-based foods",
    "Fats",
    "Vegetable fats",
    "Olive tree products",
    "Vegetable oils",
    "Olive oils",
    "Extra-virgin olive oils",
    "Virgin olive oils"
  ],
  "category_path": [
    "Plant-based foods and beverages",
    "Plant-based foods and beverages/Plant-based foods",
    "Plant-based foods and beverages/Plant-based foods/Olive tree products",
    "Plant-based foods and beverages/Plant-based foods/Olive tree products/Olive oils",
    "Plant-based foods and beverages/Plant-based foods/Olive tree products/Olive oils/Virgin olive oils",
    "Plant-based foods and beverages/Plant-based foods/Olive tree products/Olive oils/Virgin olive oils/Extra-virgin olive oils"
  ],
  "attrs": {
    "Serving size": "15 ml",
    "Nutri-Score": "B",
    "NOVA group": "2",
    "Eco-Score": "E",
    "Ingredients analysis": [
      "palm-oil-free",
      "vegan",
      "vegetarian"
    ],
    "Countries": "United States",
    "Country tags": [
      "united-states"
    ],
    "Country names": [
      "United States"
    ],
    "Category": "Plant-based foods and beverages",
    "Energy (kcal/100g)": "800 kcal",
    "Fat (g/100g)": "93.3 g",
    "Saturated fat (g/100g)": "13.3 g",
    "Sugars (g/100g)": "0 g",
    "Salt (g/100g)": "0 g",
    "Protein (g/100g)": "0 g",
    "Dietary restrictions": [
      "vegan",
      "vegetarian"
    ],
    "Price source": "estimated_unit_model",
    "Pricing bucket": "olive_oil",
    "Estimated unit price": "28.68 USD/l (default 500ml (no package qty), source=none, bucket=olive_oil)",
    "Margin source": "modelled_category_margin",
    "Modelled margin": "22% (bucket=olive_oil base=22%)",
    "Popularity source": "open_food_facts_unique_scans",
    "Unique scans (Open Food Facts)": "0"
  },
  "attr_keys": [
    "Category",
    "Countries",
    "Country names",
    "Country tags",
    "Dietary restrictions",
    "Eco-Score",
    "Energy (kcal/100g)",
    "Estimated unit price",
    "Fat (g/100g)",
    "Ingredients analysis",
    "Margin source",
    "Modelled margin",
    "NOVA group",
    "Nutri-Score",
    "Popularity source",
    "Price source",
    "Pricing bucket",
    "Protein (g/100g)",
    "Salt (g/100g)",
    "Saturated fat (g/100g)",
    "Serving size",
    "Sugars (g/100g)",
    "Unique scans (Open Food Facts)"
  ],
  "dietary_restrictions": [
    "vegan",
    "vegetarian"
  ],
  "countries": "United States",
  "ingredients_analysis": [
    "palm-oil-free",
    "vegan",
    "vegetarian"
  ],
  "nutri_score": "B",
  "eco_score": "E",
  "nova_group": "2"
}
```

### One value per brand

Open Food Facts documents `brands` as a "comma separated list of brands". The extractor splits it into one `brand` value per brand (`src/off_demo_extract/brands.py`, #71), so `Alesto, Lidl` gives `["Alesto", "Lidl"]` and a facet counts `Lidl` once rather than as part of every combination it appears in.

* Each piece is trimmed and empty pieces are dropped. The order is kept: the first value is the product's main brand.
* A piece that is only a company legal form (`LEGAL_FORMS` in `brands.py`: `Inc.`, `LLC`, `Ltd`, `GmbH`, `S.A.`, `S.L.`, `Co.` and similar) stays with the piece before it, as written: `Cento, Cento Fine Foods, Inc.` gives `["Cento", "Cento Fine Foods, Inc."]` and `Divine Flavor, LLC` gives one brand.
* Case and spelling are kept as written: `Lidl` and `lidl` are two values (PRISM handles casing).
* Only a comma splits: `Belbake ( Lidl )` and `Deluxe Lidl` stay one value each.
* The price model still reads the raw `brands` string, so no price changes.

### Multi-valued attributes

`attrs` is intended to be indexed as an Elasticsearch `flattened` field, and
`flattened` indexes **each element of an array** as its own keyword. So the
shape a value is written in decides whether it can be queried:

| written as | `{"term": {"attrs.Labels": "no-gluten"}}` | `terms` aggregation |
| :--- | :--- | :--- |
| `["no-gluten", "vegetarian", "green-dot"]` | matches | three buckets, one per value |
| `"no-gluten, vegetarian, green-dot"` | no match | one bucket: the whole string |

Six attributes are read from an Open Food Facts **list** field and are
therefore written as lists:

| attribute | Open Food Facts source |
| :--- | :--- |
| `Labels` | `labels_tags` |
| `Allergens` | `allergens_tags` |
| `Ingredients analysis` | `ingredients_analysis_tags` |
| `Dietary restrictions` | derived from `labels_tags` + `ingredients_analysis_tags` |
| `Country tags` | `countries_tags` |
| `Country names` | `countries_tags`, each id's English name in the countries taxonomy |

Every other attribute is a single value and stays a string. **That distinction
cannot be recovered from the value itself**: `Modelled margin`, `Estimated unit
price`, `Serving size` and `Quantity` all carry commas *inside* one legitimate
value — `"10x 23g (5x 46 g), Net: 230 g"` is one quantity, not two. Splitting
`attrs` values on `", "` anywhere downstream shreds them. The list/scalar
distinction is made once, at the writer, where the source is still a list.

`Countries` looks like a list and is not one. It is read from the free-text
`countries` field, which is prose written by whoever edited the product — the
dump carries `"France, United States"`, `"Frankreich,Deutschland"` and
`"France,États-Unis,en:france"` — so it stays one string, never split on commas.
Open Food Facts publishes the canonical list separately as `countries_tags`, and
that list is written beside it as `Country tags`: the tag ids with `en:`
stripped, in source order (`"France,États-Unis,en:france"` comes with
`["france", "united-states"]`). Both are kept, so each consumer chooses: the
prose to display as written, the tag ids to filter or facet on
([#50](https://github.com/alexander-marquardt/open-food-facts-ndjson-extractor/issues/50)).
`Country names` holds the English names of those ids in the same order and with
the same length (`["France", "United States"]`), so a name pairs with its id by
position. They are read from the Open Food Facts countries taxonomy, a pinned
snapshot of
[`https://static.openfoodfacts.org/data/taxonomies/countries.json`](https://static.openfoodfacts.org/data/taxonomies/countries.json)
(`PINNED_COUNTRIES_TAXONOMY_SHA256` in `src/off_demo_extract/taxonomy.py`), and
never from a table in this repo. An id the snapshot lacks reads de-slugged, as
category labels do. The file is read from `countries.json` beside the categories
snapshot (`data/json_source/` by default), or from `--countries-taxonomy <path>`.
Its pin works like the categories pin: a file whose digest differs stops the run
unless `--allow-unpinned-countries-taxonomy` is passed, and nothing is downloaded
unless `--fetch-countries-taxonomy` is passed. One difference: if no file is at
the default path, the run still builds, without `Country names`, and logs a
warning. If a path you named with `--countries-taxonomy` is missing, the run
stops. `--no-taxonomy` reads neither snapshot.
`Country tags` and `Country names` are in `attrs` only; neither has a per-fact field of its own.

The same distinction carries into the per-fact fields below: `labels`,
`allergens` and `ingredients_analysis` are lists, `countries` is one string, and
each is written exactly as its `attrs` entry holds it.

## Per-fact fields

Seven attributes are **also** written as top-level fields of their own:

| field | from `attrs` | shape |
| :--- | :--- | :--- |
| `labels` | `Labels` | list |
| `allergens` | `Allergens` | list |
| `countries` | `Countries` | string |
| `ingredients_analysis` | `Ingredients analysis` | list |
| `nutri_score` | `Nutri-Score` | string |
| `eco_score` | `Eco-Score` | string |
| `nova_group` | `NOVA group` | string |

**Why a field and not just an attribute.** `attrs` is one `flattened` blob. A
field of its own is individually weightable, individually facetable, and visible
in the schema — so a query can reach *that fact* rather than reach into a blob.
`no-gluten` is the example that made the case: it is the second most common label
in the catalog, and inside `attrs` it was reachable only where a product carried
no other label.

**Values are the source's.** Nothing here cleans, normalises or re-cases a value.
Each field is the `attrs` entry verbatim, so the two can never disagree about one
fact — and `attrs` keeps every promoted key, because it is the inspection surface
and downstream readers target it by name.

**`Nutri-Score`, `Eco-Score` and `NOVA group` are data only.** They are emitted
because they are in the source, and they should not be presented as graded health
claims. Open Food Facts contributors enter per-serving figures into the per-100g
fields, and the grades are computed from those: this dump contains confectionery
recording `Sugars = 0 g/100g` and therefore graded Nutri-Score A at roughly 94%
sugar. Emitting the value is faithful; displaying it as a health grade would make
an unreliable number more prominent rather than less.

**Not promoted, deliberately.** The merchandising internals (`Modelled margin`,
`Margin source`, `Price source`, `Pricing bucket`, `Popularity source`,
`Estimated unit price`, `Unique scans`) stay inside `attrs`: they are reachable
for inspection and never belong in shopper-facing recall. So do the nutrition
numerics (`Fat`, `Protein`, `Sugars`, `Salt`, `Fiber`, `Energy`, `Saturated fat`,
`Serving size`, `Quantity`) — a number rendered as text (`"1.2775 g"`) matches no
useful query. `Category` is not promoted either: it is `taxonomy_tags[0]` by
construction and the hierarchy facet reads `category_path`, so a field would be a
third spelling of a fact the document already carries twice. `Dietary
restrictions` already *is* a top-level field, derived from the same two sources
`labels` and `ingredients_analysis` are read from.

## Why the description carries no attributes

`description` used to end with a `Key specifications:` run of eighteen `attrs`
entries, appended to compensate for products whose source text is thin. Measured
on 500 documents of a built catalog, that tail is far smaller than the cost:

| source text | share |
| :--- | ---: |
| absent (title only) | 1% |
| ≈ a restatement of the title | 4% |
| short, `generic_name`-ish (<45 chars) | 15% |
| **a substantial ingredient list (≥45 chars)** | **79%** |

79% of products already carry real retail text, and the block diluted exactly
those: the median description was 592 characters and 153 after removing the block
and the title prefix, so roughly three quarters of the field was not product
prose. BM25 normalises by field length, so the padding actively down-weighted the
text it was glued to. Its label words discriminate nothing either — a search for
`Allergens` or `Nutri-Score` in `description` matched **every** document in the
catalog.

The facts are not lost. The ones worth reaching exactly are now
[fields of their own](#per-fact-fields), and every attribute remains in `attrs`.

## Category hierarchy

Open Food Facts ships `categories_tags` (and an identical `categories_hierarchy`)
on every product, but **those are not a single path** — they are the flattened
*union of every ancestor category* drawn from the Open Food Facts category
taxonomy, which is a directed acyclic graph (a category can have several
parents). Naively joining the tags with `/` mixes parallel roots and sibling
branches and yields a nonsense path.

To produce a real hierarchy — the same cumulative-path shape merchandising tools
use for drill-down facets — the extractor loads the public OFF category taxonomy
and walks it:

1. **Once per run**, give every category one **primary** parent (see [Canonical
   parents and the tie-break](#canonical-parents-and-the-tie-break)) and
   enumerate every root→node path over the full `parents` DAG. The path following
   the primary parent at every hop is the category's **primary address**; the
   others are its **alternates**. The whole taxonomy, in every language — the same
   graph for every catalog, so a category's addresses never depend on which
   product you are looking at.
2. Keep the product's tags that exist in the taxonomy (drops noise and
   foreign-language-only nodes for the target language).
3. Pick the most specific of those tags as the **primary leaf**, and keep the
   others that are not already on its chain as alternate leaves. Walk from each to
   a **global** taxonomy root — materialising ancestors the product never tagged,
   in whatever language the taxonomy files them under.
4. Emit cumulative `/`-joined path strings using the taxonomy's localized display
   names: the primary address alone as `category_path_primary`, and the union
   across every address as `category_path`, primary first.

Note where the target language does and does not apply. It decides step 2 —
which categories a product may be *filed under*, and which values the flat
`taxonomy_tags` field may carry — and it decides the labels in step 4. It does not
decide step 1. Nor does it reach `xx:`, which is not a language but upstream's
marker for a node whose name is the same in every language: those 34 nodes are
filable in **every** catalog.

Filtering the *graph* by language used to delete every edge
through a filtered node as well, which orphaned that node's children into roots
of a locale-shaped forest: an English run walked a graph with **161** roots
where the taxonomy has **92**, a Spanish one 161 and a French one 130, so the
same category sat at a different depth in each catalog. Now one language-blind
graph serves all three, and a chain crosses a foreign ancestor instead of being
severed at it — `en:pate` reaches `Meats and their products/Prepared meats/
Charcuteries diverses/Pâté` rather than being filed as a top-level `Pâté`.

The visible cost is that one segment: of the 8,965 nodes an English path may
contain, 26 are foreign and 20 of those have no English or `xx` name, so they
render de-slugged from their own language. It applies to 0.9% of the categories
an English catalog can file under, and it buys back their true lineage.

The values below are the real output of `category_addresses` for those tags
against the pinned snapshot, not a sketch — reproduce them with:

```bash
uv run python -c "
from pathlib import Path
from off_demo_extract.taxonomy import (load_taxonomy, build_canonical_parent_map,
    AddressIndex, category_addresses, path_strings)
tax = load_taxonomy(Path('data/json_source/categories.json'))
ex = {'en:null', 'en:unknown', 'en:undefined'}
cp = build_canonical_parent_map(tax, exclude=ex)
a = category_addresses(['en:plant-based-foods-and-beverages', 'en:beverages',
    'en:hot-beverages', 'en:plant-based-beverages', 'en:teas', 'en:tea-bags'],
    tax, ex, 'en', canonical_parents=cp,
    address_index=AddressIndex(tax, cp, exclude=ex))
print(*path_strings(a.primary), sep='\n'); print(); print(*path_strings(a.entries), sep='\n')"
```

```text
raw tags:   en:plant-based-foods-and-beverages, en:beverages, en:hot-beverages,
            en:plant-based-beverages, en:teas, en:tea-bags        (a flat DAG union)

category_path_primary:                                  (the address it leads with)
  [ "Beverages and beverages preparations",
    "Beverages and beverages preparations/Beverage preparations",
    "Beverages and beverages preparations/Beverage preparations/Tea leaves",
    "Beverages and beverages preparations/Beverage preparations/Tea leaves/Tea bags" ]

category_path:                              (12 values; a prefix already present is
  [ "Beverages and beverages preparations",              not repeated)
    "Beverages and beverages preparations/Beverage preparations",
    "Beverages and beverages preparations/Beverage preparations/Tea leaves",
    "Beverages and beverages preparations/Beverage preparations/Tea leaves/Tea bags",
                                                       ^ the primary above, in full
    "Beverages and beverages preparations/Beverages",
    "Beverages and beverages preparations/Beverages/Hot beverages",
                                                       ^ en:hot-beverages' address
    "Plant-based foods and beverages",
    "Plant-based foods and beverages/Plant-based beverages",
    "Plant-based foods and beverages/Plant-based beverages/Teas",
    "Beverages and beverages preparations/Beverages/Hot beverages/Teas",
    "Beverages and beverages preparations/Beverages/Plant-based beverages",
    "Beverages and beverages preparations/Beverages/Plant-based beverages/Teas" ]
                                                       ^ en:teas' three addresses
```

Three things in that block are worth reading twice. The primary leaf is
`en:tea-bags` — the most specific tag — so the address the product leads with is
its `Tea leaves/Tea bags` lineage, *not* the `Teas` one. `en:hot-beverages` and
`en:teas` are kept as **alternate leaves** because neither sits on that primary
chain, and each contributes its own addresses. And `en:teas` alone accounts for
three of them: it has two parents (`en:hot-beverages`, `en:plant-based-beverages`)
and `en:plant-based-beverages` itself has two (`en:beverages`,
`en:plant-based-foods-and-beverages`), so the fork one hop up multiplies through.
Four entries of primary become **twelve** values in the field, and the product is
reachable by every one of them.

### Canonical parents and the tie-break

Step 1 is what makes the hierarchy usable for faceting, and it is the reason the
walk is anchored globally rather than to the product's own tags. Two properties
have to hold, and both are covered by tests in `tests/test_taxonomy.py`:

- **One primary address per category, and one address *set*.** A category's
  addresses come from the run-wide graph, so every product carrying it resolves
  it to the same set of paths with the same primary. Anchoring only to the
  product's own tags broke this whenever a product omitted an intermediate tag:
  the walk stopped at whatever the product happened to hold and invented a
  shorter path, so the same category showed up at two addresses **depending on
  the product**, and its facet count split in two. Several addresses that are a
  property of the *taxonomy* are a different thing entirely, and are the shape the
  source data actually has.
- **A prefix-closed union per product.** `category_path` carries every cumulative
  prefix of every address the product holds, so a value's ancestors are always
  values of their own and a drill-down never meets a level with no bucket.
  `category_path_primary` is additionally a single chain, and is the head of
  `category_path`.

The canonical parent of each node is chosen by **fewest hops to a taxonomy root**,
and **on a tie the lexicographically smallest canonical id wins**. The tie-break
is not a corner case: 2,545 of the 14,457 categories have several parents and
1,070 of those tie on depth, so it decides nearly half the multi-parent cases.

It has to be *stable across taxonomy refreshes* — if a category's address moved
between rebuilds, previously authored merchandising rules would silently stop
matching. Lexicographic order depends only on the set of tied ids, so upstream
re-ordering a `parents` list cannot move an address. On the current taxonomy all
2,545 multi-parent nodes already list their parents in lexicographic order, so
this rule agrees with the upstream authored order on every tie today, while not
being hostage to it.

Selecting a primary parent this way picks 14,365 of the taxonomy's 17,134 parent
edges and orphans **zero** categories: every non-root keeps exactly one primary
parent and all 92 roots stay roots. The other 2,769 edges are **not dropped** —
they are what the alternate addresses are enumerated from.

Each run's report carries a `category_path_addresses` block. Three of its counts
must read zero — the categories at more than one *primary* address, the categories
that rendered under more than one label, and the labels claimed by more than one
category — and the extraction log says so if any does not. The rest of the block
is measurement, not a gate: the products and categories at several addresses, the
distinct `category_path` values, and the mean and maximum values per product.
**Those last three size every downstream `category_path` aggregation** — one still
sized for the collapsed cardinality truncates silently, and a truncated facet
panel lies.

Take them from **the report of the run that built the catalog you are sizing
against**, never from a figure quoted in prose. Every such figure — here, in the
pull request, or in a build report — is a property of *one population*: one
locale's membership rules over one input bound. A run that keeps more products
reaches more distinct paths, so a quoted count is a measurement of that build and
never a ceiling.

There is a real ceiling, and it comes from the taxonomy rather than from any
build. A product can only be filed under a node this catalog's language filter
makes eligible, so every path it can emit is a prefix of some eligible node's
address. Counting those over the pinned snapshot, with the default
`--category-exclude`, gives **21,655** distinct path strings for `en`, **22,296**
for `es` and **27,696** for `fr`. No catalog built that way can exceed its
locale's number however loose its *product* filters are, which is what makes
`verify_index.py`'s 30,000-term request safe rather than lucky. Reproduce with:

```bash
uv run python -c "
from pathlib import Path
from off_demo_extract.taxonomy import (load_taxonomy, build_canonical_parent_map,
    AddressIndex, default_keep_prefixes, category_addresses, path_strings)
from off_demo_extract.category_tags import CategoryVocabulary
tax = load_taxonomy(Path('data/json_source/categories.json'))
ex = {'en:null', 'en:unknown', 'en:undefined'}
cp = build_canonical_parent_map(tax, exclude=ex)
idx = AddressIndex(tax, cp, exclude=ex)
for lang in ('en', 'es', 'fr'):
    paths = set()
    for node in CategoryVocabulary.for_catalog(tax, default_keep_prefixes(lang), ex).eligible:
        paths.update(path_strings(category_addresses([node], tax, ex, lang,
            canonical_parents=cp, address_index=idx).entries))
    print(lang, len(paths))"
```

### Several addresses per product

The source taxonomy is a DAG: 2,545 of its 14,457 nodes have more than one
parent, and a node one hop below such a fork inherits the fork whether or not it
has several parents itself. **The inherited forks are most of the effect, so
counting multi-parent nodes badly undercounts it.** Over the pinned snapshot,
**7,717** nodes sit at more than one address — 3.0x the 2,545 that have more than
one parent, and that figure needs nothing but the snapshot:

```bash
uv run python -c "
from pathlib import Path
from off_demo_extract.taxonomy import (load_taxonomy, build_canonical_parent_map,
    AddressIndex, parents_of)
tax = load_taxonomy(Path('data/json_source/categories.json'))
ex = {'en:null', 'en:unknown', 'en:undefined'}
idx = AddressIndex(tax, build_canonical_parent_map(tax, exclude=ex), exclude=ex)
print(sum(1 for n in tax if len(parents_of(tax, n)) > 1),
      sum(1 for n in tax if len(idx.addresses(n)) > 1))"
```

The same gap shows up per product, and there the number depends on the catalog,
so here is the one that was measured and the population it was measured over.
**Population:** the 108,380 records an `en --require-category
--require-category-path` run keeps from the whole 4,241,020-line export — a
`product_name_en` (or `lang=en` with a `product_name`), a description, a front-`en`
image, at least one category tag surviving curation, and a root-anchored primary.
That count reproduces this catalog's build manifest exactly, which is what says
the measurement is of the real catalog. **Method:** a product is multi-addressed
when its `category_path` is longer than its `category_path_primary`; its leaf is
`category_leaves(...)[0]`; a leaf is multi-parent when `parents_of` returns more
than one. **Result:** 65,743 products (60.7%) sit at more than one address, and
**49,915 of those — 75.9% — have a single-parent leaf**, multi-addressed only
because something further up their lineage forks. Counting by multi-parent leaf
instead finds 15,828 products and so **undercounts the affected set by 4.2x**.

Both the 60.7% and the 4.2x are properties of that population. A build that keeps
more products, or a different locale, gets different ones — the ratio is stable
in shape, not in value.

Two shapes occur, they read very differently, and both are emitted:

- **Pure divergence** — the fork's parents sit under different global roots and
  share no ancestor. `en:cheeses` is `Dairies/Fermented milk products/Cheeses`
  *and* `Fermented foods/Fermented milk products/Cheeses`. To a shopper this is
  two unrelated departments. 412 of the 2,545 multi-parent nodes are this shape.
- **A reconvergent diamond** — the branches split below a common ancestor and
  rejoin at the fork, so both addresses share a prefix. 2,133 of the 2,545 are
  this shape, so it is the majority case, not the exotic one.

`en:peanut-butters` carries both at once: two addresses that split at
`Plant-based foods` and rejoin at `Legume butters`, and a third from the separate
root `Spreads`.

**Going from a breadcrumb back to a category id needs the pairing, not the
string.** `category_path_entries` returns `(canonical_id, cumulative_path)` pairs,
and the two are not in bijection in either direction: one id now appears at
several paths, and four nodes in the pinned snapshot render to a full path string
another node also claims (in a French catalog, `…/Vins italiens/Chianti` is
claimed by both `en:chianti` and `it:chianti`). Read the pair.

### One label per category

The flat `taxonomy_tags` list is still emitted alongside the hierarchical
`category_path` (it also drives pricing-bucket matching and the `attrs.Category`
field). Both are derived from the product's `categories_tags`, and **both take a
category's label from one function** — `display_label` in
`src/off_demo_extract/taxonomy.py` — so a change to how categories are named
cannot reach one field and not the other.

That label is the taxonomy's `name` for `--lang`, falling back to English, then
`xx`, then a prettified slug. It is preferred over de-slugging the tag id because
it is the upstream-authored human label: it carries correct hyphenation
(`Plant-based foods`), disambiguating parentheticals (`Crackers (Appetizers)`)
and casing that a mechanical de-slug destroys — and, unlike a slug, it is
localized. All 8,939 English-backbone nodes have an English name, so the slug
fallback never fires on that backbone.

One thing is changed about that name and only one: **its first character is
upper-cased when it is a lowercase letter**, and no other character is touched.
Upstream does not capitalize consistently — 92 of the 8,939 English-backbone
names begin lowercase (`ice creams`, `chorizo`, `baker's yeast`), as do 49
Spanish and 208 French names — so a real product reads
`Desserts/Frozen desserts/Ice creams and sorbets/ice creams/Ice cream tubs`
mid-breadcrumb and carries the same uncapitalized value in its `taxonomy_tags`
row, since both fields render from the same labeller. It is not `str.capitalize()`, which would flatten the rest of
the string and cost `dried Toothed wrack` its species capital; a name starting
with a capital, a digit or a punctuation mark (`10% red wine`,
`% de matières grasses`) is returned byte-identical. The slug fallback
already capitalized its first character, so the same node used to render
`Saint-émilion` when the taxonomy had no name for it and `saint-émilion` when it
did; one helper now decides the casing for both. All 92 were read before the rule
was chosen, and none is deliberately lowercase; they are kept verbatim in
`tests/fixtures/off_real_lowercase_names.json` so a taxonomy refresh is checked
against the same question. **The source file is not modified** — this is how a
label is presented, not what upstream says.

`taxonomy_tags` used to de-slug the tag id itself. That gave the same node two
spellings across the two fields (`Plant based foods` next to `Plant-based
foods`), so nothing could relate a flat value to a path segment by string: over
the first 200,000 lines of the public export, only 75.1% of products had every
self-tagged chain node's label present verbatim in `taxonomy_tags`; it is now
100% — the last 0.002% being the three products the flat field's length cap used
to truncate, described in [How long the flat list is](#how-long-the-flat-list-is).
Because the de-slug worked off the `en:`-prefixed tag id, it also emitted English
labels in **every** locale — a Spanish catalog rendered `Plant based foods` in
`taxonomy_tags` and `Alimentos de origen vegetal` in `category_path`, in the same
document. Both fields are now localized together.

Where the taxonomy has no translation the label falls back to English in both
fields, which is a gap in the upstream taxonomy rather than a disagreement
between the fields: of the 8,939 English-backbone nodes, 86.0% have a French name
and 34.6% a Spanish one.

Note that the two fields are *relatable*, not identical: `category_path` is
anchored to a global taxonomy root, so it materialises ancestors the product
never tagged, and those ancestors are legitimately absent from `taxonomy_tags`.
`tests/test_category_label_agreement.py` pins the direction that must hold —
every chain node the product *did* tag appears verbatim in `taxonomy_tags` — by
exact string, on real Open Food Facts records.

### How long the flat list is

`taxonomy_tags` carries at most 20 values. The cap is not a storage rule: the
field was introduced carrying 3 values and raised to 20 in "Increased the number
of categories extracted" with no reason recorded, and nothing downstream reads a
length — PRISM maps the field as a `terms` facet, which has none. It is kept
because Open Food Facts occasionally tags a product very heavily (33 tags is the
most in the first million records) and an unbounded field has no ceiling at all,
not because a measured cost forces one: removing it outright would add 205 bytes
to 10.5 MB of emitted tag payload, +0.002%.

What the cap must not do is drop a tag the product's own `category_path` needs.
It used to. The cap was applied by walking the tags in order and stopping, which
drops the *tail* — and Open Food Facts orders `categories_tags` roughly
general-to-specific, so the tail is where a product's most specific tags are. Over
the first 200,000 records of the public export, 6 of 135,716 tagged products
have more eligible tags than the cap and 3 of those lost a node of their own
chain to it: `0036800388352` its `Basmati rices`, `0051933012707` and
`0078742086774` their `Peas` — a `category_path` segment with no flat
counterpart, which reads exactly like the labelling divergence fixed above and is
not one.

So the product's chain is reserved: every tag on it survives, and the cap governs
the remaining, *incidental* tags. That makes the invariant hold by construction
rather than by there happening to be few enough tags — raising the cap to 24
would have covered the longest list in that sample and left the same defect
waiting for the 25-tag product two paragraphs up. Selection changes; **order does
not**, so `taxonomy_tags[0]` is still the primary tag's label, which `attrs` and
the generated description read back. On the 15,687-record English catalog that
those 200,000 lines produce, the fix changes 2 documents (both gain `Peas` in
place of `Cooked garden peas`) and the file shrinks by 28 bytes.

A chain longer than the cap would take the list past 20 rather than lose a
segment. None exists today — the deepest chain in that sample is 9 nodes — and
the run report counts the case so a deeper taxonomy says so rather than
silently reopening the defect.

Every run reports what the cap discarded, in a `taxonomy_tags_cap` block: the
number of products truncated, the number of labels dropped, the labels
themselves, and the longest eligible list seen. A tag dropped here is *valid* —
it survived curation — so it appears nowhere else in the report, and the emitted
field has no marker distinguishing a shortened list from a short one.
`tests/test_category_tag_cap.py` pins both halves on real records: no chain node
is ever the casualty, and the incidental tags past the cap are still dropped.

### Tags that are not taxonomy categories

A product's `categories_tags` are **not** guaranteed to be taxonomy nodes. Legacy
tags, contributor-entered tags and tags upstream has since renamed all ride along
in the export. Measured over the first 300,000 records of the January 2026 dump
against the pinned 14,457-node snapshot, after the `en:undefined`/`en:null`
sentinels `--category-exclude` already removes:

| | |
| :--- | ---: |
| products with a real category tag | 218,239 |
| tag instances | 1,171,851 |
| instances with no taxonomy node | 49,962 (4.26%) |
| distinct such tags | 7,712 |
| products carrying at least one | 42,727 (19.6%) |
| products where *every* tag is one | 5,456 (2.50%) |

Those tags used to be rendered into the searchable `taxonomy_tags` field as if they
were canonical. `Groceries` alone was searchable on 6,299 documents of the built
English catalog — a value with no node in the hierarchy, so it can never be a
`category_path` segment and can never be authored as a merchandising rule value.
It is also a value the labeller has no `name` to render, only a slug.

Each tag now goes through, in order:

1. **A curated alias map** — `TAG_ALIASES` in
   `src/off_demo_extract/category_tags.py`, an id upstream retired mapped to the
   node that *is* that category today (`en:easter-food` →
   `en:easter-foods-and-drinks`). Most entries are derived from upstream's own
   synonym lines, which is where a rename leaves its trace; the two that are not
   are marked inline. Aliases are canonicalizations, never generalizations: a tag
   is never filed under a *broader* node, because that would put a product in a
   category it never claimed.
2. **A curated drop list** — `TAG_DROPS`, each entry carrying the reason it is
   refused. `en:groceries` is 36.6% of all unresolvable instances on its own and
   is contentless in a grocery catalog; `en:aoc-cheeses` and `en:labeled-cheeses`
   are label *attributes* rather than places in a product hierarchy.
3. **Membership in the run's category vocabulary** — the same node set a product
   may be *filed under*, so the flat field and the tip of the path cannot draw on
   different vocabularies. A tag that is a real node but in a language this
   catalog does not file under (`fr:charcuteries-cuites` in an English catalog)
   is refused here too: no English product is filed under it either, so leaving
   it in the flat field produces a value that is searchable but never facetable.
   The same node can still appear as an intermediate *path segment*, because a
   path walks the language-blind graph — an English product filed under
   `en:poultry-hams` passes through `fr:charcuteries-cuites`, which is where that
   category genuinely sits. `xx:` is the exception, and is not a language: it
   marks the 34 nodes upstream names identically in every language (`xx:tofu`,
   `xx:dumplings`, `xx:sake`), so every catalog files under them.

**A refused value never refuses its record.** Dropping the record on an
unresolvable tag would cost 19.6% of tagged products; dropping only the offending
value costs 2.50%, because in 87% of cases the product has a complete valid
lineage and one junk tag riding along. The 2.50% that end up with nothing are
exactly the products `--require-category-path` already drops.

Every run reports what it refused, in a `category_tag_curation` block: totals by
reason, the distinct unresolvable-tag count, the rate, and the worst offenders by
name. The rate is meant to be read per run — this defect was originally found by
reverse-mapping a built index against the taxonomy, which nobody should have to
do twice.

The taxonomy file is a **pinned snapshot** of
[`https://static.openfoodfacts.org/data/taxonomies/categories.json`](https://static.openfoodfacts.org/data/taxonomies/categories.json),
read from `data/json_source/categories.json` alongside the dump. Override its
location with `--taxonomy <path>`. Display names follow `--lang`, so the French
and Spanish personas get localized category labels — in `taxonomy_tags` as well
as in `category_path`.

### The snapshot is pinned, and a run that cannot get it stops

Every category address is a function of this one file, so a run that quietly
built against a different copy of it would move `category_path` values for
reasons nothing in the output records. Two guards make that impossible to do by
accident, and both refuse rather than fall back:

- **A missing snapshot is an error.** It used to be a cache miss that downloaded
  today's upstream taxonomy and carried on, which is the pin failing open at the
  one moment it was needed. Pass **`--fetch-taxonomy`** to download it on
  purpose; that puts the refresh on the command line, and so into the build
  record. (The default location now sits inside `data/json_source/`, the
  read-only source dump directory, which is a second reason a build should not
  be writing there on its own.)
- **A snapshot that is not the pinned one is an error.** The expected digest is
  `PINNED_TAXONOMY_SHA256` in `src/off_demo_extract/taxonomy.py` — the same
  `sha256` the build records under `builds/` carry as `pinned_taxonomy_sha256`.
  A mismatch names both digests and stops. Moving the pin means editing that
  constant in a commit, where it can be reviewed against the catalog churn it
  causes; building against some other file for a one-off needs
  **`--allow-unpinned-taxonomy`**, said out loud.

Both refusals exit `2` — "the run could not be carried out" — rather than
producing a catalog.

### Category-hierarchy flags

Two separate flags control the hierarchy. They are easy to confuse, so here is
exactly what each does:

- **`--no-taxonomy`** — turns the hierarchy feature *off entirely*. The extractor
  does **not** load (or download) the taxonomy, and every product is written with
  an empty `category_path` (`[]`). The flat `taxonomy_tags` field is still written,
  but with no taxonomy there are no display names to read, so its labels fall
  back to a prettified slug of the tag id — English, and without the taxonomy's
  hyphenation or parentheticals. With no taxonomy there is also no vocabulary to
  validate tags against, so only the curated drop list applies and the rest are
  emitted unchecked; refusing everything would blank the field for the whole run.
  Use this when you don't need the hierarchy and are not relying on category
  labels — it is also the only way to run with no snapshot on disk at all, since
  a taxonomy the run *is* using has to be the pinned one.
- **`--require-category-path`** *(default: on)* — **drops products whose
  `category_path` can't be reconstructed**, so the catalog is uniformly
  drill-down-faceted. This is a small tail — roughly 2–6% of otherwise-clean
  records in the EN/FR/ES full runs. Pass `--no-require-category-path` to keep
  those products with an empty `category_path` instead.

  "Reconstructed" means **anchored**, not merely non-empty: the chain has to
  reach one of the taxonomy's 92 global roots, not just start somewhere. A path
  that starts mid-taxonomy files its categories at an address no other catalog
  agrees with, and it is non-empty and well-formed, so an emptiness test cannot
  see it.

  On a default run this refuses nothing — the graph the chain walks is the whole
  taxonomy, so its roots *are* the 92. (Before traversal went language-blind,
  the language filter severed 455 chains per 300,000 records of the January 2026
  dump for English and 2 for French, 6 of which also cleared the
  title/description/image filters and were dropped.) What can still strand a
  chain is `--category-exclude` naming a mid-taxonomy node, which orphans
  everything beneath it. Every refusal is named in the report's
  `category_path_anchoring` block, which is populated whether or not the gate is
  on — the standing zero is what shows the forest still has exactly the
  taxonomy's roots.

The interaction is the part to watch: with `--no-taxonomy` *every* path is empty,
so naively "requiring a path" would drop **every** product and produce an empty
file. To prevent that, **`--no-taxonomy` automatically disables the
require-path gate** (a log line notes this). The same graceful handling applies
if the taxonomy simply fails to load (e.g. no network on first run): paths come
out empty, the gate is disabled, and the run continues rather than crashing or
silently emitting an empty dataset.

| Flags | `category_path` | Products dropped for an unresolved path? |
| :--- | :--- | :--- |
| *(default)* | populated from the taxonomy | **Yes** — the ~2–6% empty tail, plus anything `--category-exclude` stranded |
| `--no-require-category-path` | populated from the taxonomy | No (both are still counted in the report) |
| `--no-taxonomy` | always `[]` | No (gate auto-disabled) |
| taxonomy fails to load | always `[]` | No (gate auto-disabled, with a warning) |

## Verifying a build

A catalog passes through three artifacts, and each one is checked against the
one before it. The chain matters: a claim about an index that rests only on the
code that wrote it is not a check.

| Stage | Script | Reads | Answers |
| :--- | :--- | :--- | :--- |
| Artifact | `scripts/verify_catalog.py` | the NDJSON + the pinned taxonomy snapshot | is the file tree-shaped, anchored, and inside the snapshot's vocabulary? How many brand values does it hold, and how many are left unsplit? |
| Identity | `scripts/build_manifest.py` | the run reports, the finished catalogs | what was this built *from*, by checksum? |
| Index | `scripts/verify_index.py` | a live index + the manifest | does what got loaded match what was built? |

The third stage is the one that used to be missing, and its absence cost
something concrete: `catalog_fr_v13` held 195,209 documents where its extract has
222,955 distinct ids, and the 12.5% shortfall survived months and three index
generations because no check ever put the two numbers side by side.

### What a build was made from

The extractor's report carries an `inputs` block: the name, size, mtime and
sha256 of the dump, the taxonomy (with the node and global-root counts of what
was loaded), the pricing config and the countries taxonomy. An input the run did
not read is `null`. The checksums are taken on every run, before the extraction,
so even a ten-record sample reads the whole dump once; there is no flag to skip
them. A dump read from a pipe is named with a `null` digest, and the log says so.

`scripts/build_manifest.py` copies those entries rather than hashing the inputs
again, so it takes no `--dump` or `--taxonomy`:

```bash
python scripts/build_manifest.py \
    --locale en:report_en.json:verify_en.json:off_en.ndjson \
    --locale fr:report_fr.json:verify_fr.json:off_fr.ndjson \
    --out builds/<date>/build_manifest.json
```

It writes nothing and exits non-zero when two locales' reports carry different
digests for the same input, when a report has no digest for the dump, the pricing
config or a taxonomy it read, or when a catalog named in `--locale` is not a
regular file. Reports written before the `inputs` block existed are refused for
that reason; re-run the extractor to pin such a build. A `--no-taxonomy` build is
pinned with `"taxonomy": null`, as long as every locale was built that way.

### Checking the catalog on disk

```bash
python scripts/verify_catalog.py \
    --ndjson data/products/off_en_v14.ndjson \
    --taxonomy data/json_source/categories.json \
    --lang en --json builds/2026-08-03/verify_en_v14.json
```

stdout is the JSON result and nothing else, so a build can capture it straight to
a file; the summary, the tolerance in force and any failure reason go to stderr.

| Exit | Meaning |
| :--- | :--- |
| 0 | every property holds (within any tolerance named on the command line) |
| 1 | the catalog fails a gate — every failing one is named in `failed` and on stderr |
| 2 | the verification could not be carried out: a file is missing, the taxonomy is not the pinned one, or a line is not a JSON object |

**The taxonomy has to be the one the catalog was built from.** Its sha256 is
checked before anything else, by the same `resolve_taxonomy` the extractor uses,
and a mismatch exits 2 naming both digests. The expected digest is
`PINNED_TAXONOMY_SHA256`, or, with `--manifest builds/<date>/build_manifest.json`,
the `taxonomy.sha256` that build recorded. Pass `--manifest` to re-check a
finished build; while building there is no manifest yet, because
`build_manifest.py` reads this script's output. `--allow-unpinned-taxonomy`
accepts any file. The JSON records the digest used (`taxonomy_sha256`) and what it
was held to (`taxonomy_pin`).

**Every property it measures is fatal, at zero tolerance.** That is a change:
`values_outside_pinned_snapshot` used to be measured and printed and then left
out of the sum that became the exit status, so a catalog none of whose values the
pinned snapshot explains exited 0 — while `verify_index.py` treats the same
condition on the index side as a failure, leaving the two ends of one rule
disagreeing about whether it was fatal.

An exception is named rather than budgeted for: `--allow-values-outside-snapshot
N`, or `--allow-values-outside-snapshot-fraction F` of the distinct values
actually checked. The fraction is **floored** to a whole number of values, so it
can never round up into permitting one more, and the tolerance in force is
recorded in the JSON (`values_outside_snapshot_tolerance` and
`..._tolerance_source`) rather than only printed — a record that says
"0 values outside the snapshot" is worth what the tolerance beside it says.

Two further rules follow from the same reasoning:

* **A run that verified nothing does not report clean.** An empty catalog, or one
  in which no record carries a `taxonomy_tags` value or a `category_path` segment,
  passes every count-based gate vacuously. It is also the denominator a fraction
  tolerance divides by.
* **Duplicate ids are reported, and fatal only under `--require-unique-ids`.**
  Two records sharing an id is a property of the upstream dump, not of anything
  the extractor constructs, and the index is keyed by id, so the duplicate
  resolves to a single document — which is exactly why `verify_index.py` compares
  `_count` against `distinct_ids` rather than against the record count. The
  duplicates are accounted for downstream rather than unexplained. The 2026-08-03
  build carries 1 / 3 / 81 of them in en / es / fr, and all three pass.
* **Brand values are reported, not gated (#71).** `distinct_brand_values` counts
  the distinct `brand` values, and `brand_values_with_comma_outside_legal_form`
  (with up to five `brand_comma_examples`) counts the ones whose comma is not a
  lone legal form joined back onto its brand: `Cento Fine Foods, Inc.` is one
  brand, `Alesto, Lidl` is two left unsplit. That second count is the
  Efficiency-Metric for the brand split, and its target is 0. A catalogue built
  before the split holds `brand` as one string. It is read as one value and its
  commas are counted, but the run does not fail on them, because the rebuild
  happens downstream.

```bash
export PRISM_ELASTICSEARCH_URL=...  PRISM_ELASTICSEARCH_API_KEY=...

python scripts/verify_index.py \
    --index catalog_fr_v13 \
    --manifest builds/2026-08-03/build_manifest.json \
    --taxonomy data/json_source/categories.json
```

It compares the index's document count against the manifest's **distinct ids**
(not its record count — an index keyed by id holds one document per id, and the
two differ by 1/3/81 for en/es/fr), reports every `taxonomy_tags` value and
`category_path` segment the pinned snapshot does not explain *and* every snapshot
label the index never uses, and says whether the index records which build
produced it. Today no index does, so that last check reports `unverifiable`
rather than pretending the manifest on the command line was confirmed by
anything; it prints the `_meta` block a loader would have to write to make the
answer real.

**A check that read nothing does not report clean here either.** This is the
same rule as the catalog side's, applied to the same class of gate: every check
here counts things that are wrong, and a count over an empty read is zero, so a
check handed nothing used to report `pass`. It is not hypothetical — against
`catalog_en_v14` before the `taxonomy_tags` rename, the flat half of
`category_vocabulary` read 0 distinct values, found 0 outside the snapshot,
reported all 14,453 snapshot labels unused, and still passed, hiding 46 real
vocabulary defects that appeared the moment the field name was corrected. A
`terms` aggregation on a field the mapping does not have is not an error:
Elasticsearch answers with an empty bucket list, `sum_other_doc_count: 0`,
`doc_count_error_upper_bound: 0` and `_shards.failed: 0`, and no signal in that
response distinguishes it from a field the index genuinely holds no values of.

So the mapping — which this script reads anyway — now confirms the fields the run
is about to aggregate on before a single bucket is counted (`mapped_fields`), and
an empty vocabulary read is a failure that names which of the two it was: the
mapping does not declare the field (a **blind** read, fix the verifier), or it
declares it and the index holds no value of it (a **legitimately empty** read,
fix the index). `snapshot_labels_unused_by_index == snapshot_labels` — "the index
uses none of the taxonomy" — stays informational, because it is now reachable
only through one of those two states, and both are already fatal.

Adding `--catalog <ndjson>` diffs the two id sets exactly and profiles the
missing ids by run length in catalog order, which is what separates a load that
dropped batches from two extracts that merely disagree record by record. It is
opt-in because it costs a pass over the NDJSON; the default run is two requests.

The whole thing is read-only by construction — one helper refuses any endpoint
outside `_search`, `_count`, `_mapping` and `_settings` — so it is safe to point
at a cluster other people are using. Results for the current indices are in
[`builds/2026-08-03/INDEX_VERIFICATION.md`](builds/2026-08-03/INDEX_VERIFICATION.md).

### Adding `category_path` to an index that is already loaded

`scripts/inject_category_path.py` sends partial `_update` operations keyed by
`_id`, which merge the one field without running the ingest pipeline — so the
embedding vectors already in `_source` are left alone.

A partial update **cannot create a document**. Elasticsearch answers an update
against an id the index does not hold with a per-item `404`, and the bulk request
itself still succeeds — so the interesting output of this tool is not what it
printed, it is what it exited with:

```bash
python scripts/inject_category_path.py \
    --index catalog_en_v14 \
    --ndjson data/products/off_en_v14.ndjson
```

| Exit | Meaning |
| :--- | :--- |
| 0 | every document sent was applied, or the misses stayed inside a tolerance that was named on the command line |
| 1 | the run completed and its outcomes fail the gate |
| 2 | the run could not complete — the bulk request itself failed |

Every per-item outcome is counted apart from the others (`updated`, `noop`,
`not_found`, `conflict`, `failed`, and `unaccounted` for documents the response
said nothing about), the applied rate is printed, and the first few ids the index
does not hold are named — enough to tell "wrong index" from "stale id set"
without a second query. The default is zero tolerance for a miss: the extract
that built an index has no legitimate reason to address a document that index
does not hold. `--allow-missing N` or `--allow-missing-fraction F` makes an
exception explicit, and the tolerance in force is printed in the report. What no
tolerance can authorise is a run that applied **nothing** — that is what pointing
at the wrong index looks like, and it always fails.

**A record whose `category_path` is empty is skipped by default.** The extractor
drops path-less products unless it is told not to (`--no-require-category-path`,
or a run with no taxonomy), so most extracts contain none — but where they exist,
sending one would write `[]` over whatever the document already holds, and this
is a backfill. They are counted and reported as `empty(skipped)`.
`--no-skip-empty` asks for the opposite reading: make the index agree with the
extract exactly, including for the products it resolves no path for, which is
the repair for a document still carrying a path an earlier extract generation
produced. It destroys a value by construction, so it has to be named; the policy
in force is printed in the report either way, alongside `empty(overwritten)`.

### Copying an index to a new generation

`scripts/reindex_v7_to_v8.py` copies a catalog index server-side with **no
ingest pipeline**, so the embedding vectors already in `_source` are carried
over verbatim instead of being recomputed, and adds the `category_path` field to
the new mapping.

The copy is asynchronous: the cluster answers the `_reindex` with a task id and
does the work afterwards. So this tool has the same honesty problem as the
injector above — it can report success for work it has not seen happen.

```bash
python scripts/reindex_v7_to_v8.py --source catalog_en_v7 --dest catalog_en_v8
```

| Exit | Meaning |
| :--- | :--- |
| 0 | the copy completed and the destination holds the source's documents (within any tolerance named on the command line) |
| 1 | the copy completed and its outcome fails a gate |
| 2 | the run could not complete — a request failed, or the destination exists and `--recreate` was not given |
| 3 | `--no-wait` only: the task was started and **nothing about it has been verified** |

The fourth status is what `--no-wait` is for. Firing a long reindex and polling
separately is a legitimate thing to want, so the flag stays — but a run that has
only submitted a task knows nothing about the copy, and returning `0` for it
made "submitted" indistinguishable from "copied and counted" to an `&&` chain.
`3` is neither a success nor an error: it says the verification is owed, and the
run prints and records the task id to discharge it with.

A source holding **0 documents** fails before the destination is created.
`dst_count == src_count` is satisfied by `0 == 0`, so an empty or misnamed source
used to report a clean copy — the same vacuous pass the injector's "a run that
sent nothing fails" rule closes. `--allow-empty-source` names the exception when
an empty index really is the intended input.

Everything the finished task reports is read and named, including
`version_conflicts`: with `op_type: create` into a freshly created destination a
conflict means the id was already there, so each one is a document that was not
copied. Misses are gated at zero by default, with `--allow-missing N` /
`--allow-missing-fraction F` (floored) as the named exception and the tolerance
in force printed with the result; `--json` writes the whole record, including
whether the copy was verified at all. What no tolerance can authorise is a
non-empty source whose destination ends up holding nothing.

## Clean data definition

- Title in target language: `product_name_{lang}` OR (`lang == {lang}` AND `product_name`) — controlled by `--lang`
- Description in target language: `generic_name_{lang}` OR `ingredients_text_{lang}` OR (`lang == {lang}` AND `generic_name`/`ingredients_text`)
- A front image matching the target language: `images.front_{lang}`
- If `--require-category` is enabled: at least one meaningful category (placeholder/empty categories excluded)
- By default, a `category_path` that resolves against the OFF taxonomy **and reaches one of its 92 global roots** — products whose hierarchy can't be reconstructed, and products whose chain starts mid-taxonomy because `--category-exclude` stranded its ancestry, are both excluded (disable with `--no-require-category-path`)
- Synthetic deterministic price (see Price Estimation)

## A small sample of cleaned NDJSON files

You can look into `data/sample-data` to see a few JSON product documents that were generated by the scripts in this repository

`data/sample-data/clean_products.ndjson` holds the first ten records a real run
wrote. It is **generated, never hand-edited** — if it disagrees with the code, the
file is wrong, not the code.

### Regenerating it

Run from the repository root:

```bash
uv run -m off_demo_extract.extract \
  --lang en \
  --require-category \
  --taxonomy data/json_source/categories.json \
  --output data/sample-data/clean_products.ndjson \
  --report data/products/clean_products_sample_report.json \
  --max-output-records 10 \
  --yes
```

Neither input is in this repository: the run needs the Open Food Facts JSONL
export at `data/json_source/openfoodfacts-products.jsonl.gz` (see [Data is not
included in this repo](#data-is-not-included-in-this-repo)) and the category
taxonomy snapshot at `data/json_source/categories.json`, which the run refuses to
start without (pass `--fetch-taxonomy` to download it deliberately).
`builds/2026-08-03-tags/build_manifest.json` pins by sha256 the two the current
sample was made from. The run is deterministic: the
same commit against the same inputs writes byte-identical output, so a
regeneration diff is a real change and not run-to-run noise.

The selection rule is "the first ten records the run writes" — there is no
curation step. `--report` is written outside `data/sample-data/` on purpose; only
the NDJSON belongs in the tracked directory.

### What keeps it honest

`tests/test_tracked_sample_gate.py` re-derives from the tracked sample what the
current code would produce for it, and fails when the two disagree. It reads only
the sample, `config/pricing_buckets.json` and the extractor's own functions, so
it runs in CI with no dump and no taxonomy snapshot. It covers the pricing and
margin chain end to end, the document's shape, and the rendered description tail.
The shape includes the two category fields: `category_path_primary` is one chain,
and `category_path` is a prefix-closed union that starts with it.

The tracked sample was generated before `category_path_primary` existed, so its
records lack that field and hold only the primary address in `category_path`. The
test module excuses that one absence by name, and fails once a regenerated sample
carries the field, so the exception is removed along with its cause.

It cannot cover the fields that can only be re-derived from the raw dump or the
taxonomy — titles, brands, image URLs, ingredient text, nutrition values, and the
labels and membership of `taxonomy_tags` and `category_path`. Checking those means
regenerating, and the dump is not something a GitHub runner can fetch, so that
half is a local step and not a CI one. The test module names the boundary in full.

## Example search results with the cleaned data
![Demo screenshot](assets/cleaned-data.png)

## Data is not included in this repo

Users must download the OFF JSONL export at: [https://static.openfoodfacts.org/data/openfoodfacts-products.jsonl.gz](https://static.openfoodfacts.org/data/openfoodfacts-products.jsonl.gz)

Then place it in the data directory:

`data/json_source/openfoodfacts-products.jsonl.gz`

The script reads `.jsonl` or `.jsonl.gz` and streams it; it does not require full decompression.

The second input, the category taxonomy snapshot, goes in the same directory as
`data/json_source/categories.json` — one place for everything a build reads. It
is **not** in the repository either, and unlike the dump it is pinned by sha256
(see [The snapshot is pinned](#the-snapshot-is-pinned-and-a-run-that-cannot-get-it-stops)),
so the copy upstream serves today may no longer be the pinned one. A first run
with an empty directory:

```bash
uv run -m off_demo_extract.extract --fetch-taxonomy ...
```

downloads it there and then checks it against the pin, telling you both digests
if upstream has moved on.

## Price Estimation

The pricing information is synthetically generated by the `extract.py` script and is not a separate tool. The price estimation logic is based on a product's category, quantity, and other attributes, using the configuration from `config/pricing_buckets.json`. This process is integrated into the main extraction pipeline.

## Project Structure

```text
ecommerce-open-food-facts/
├── data/                  # All data lives here (ignored by git)
│   ├── json_source/       # Every extraction input: the raw OFF dump, and the
│   │   │                  #   pinned category taxonomy snapshot beside it
│   │   ├── openfoodfacts-products.jsonl.gz
│   │   └── categories.json
│   └── products/          # Processed NDJSON files (The "Output")
├── src/
│   └── off_demo_extract/  # Python Package
│       ├── extract.py     # Main extraction pipeline
│       ├── brands.py      # OFF `brands` → one brand value per brand
│       ├── identity.py    # Name, size, mtime and sha256 of a file, for the report
│       ├── taxonomy.py    # OFF taxonomy graph → hierarchical category_path
│       ├── category_tags.py  # Curated aliases/drops + validation of product tags
│       └── pricing.py     # Synthetic price model
├── scripts/
│   ├── verify_catalog.py  # Re-derives the catalog's properties from the NDJSON,
│   │                      #   and fails on every one that does not hold
│   ├── build_manifest.py  # Collates the run reports: input checksums, commit, counts
│   ├── verify_index.py    # Checks a live index against that manifest (read-only)
│   ├── inject_category_path.py  # Adds category_path to an already-loaded index,
│   │                            #   and fails when the updates miss their documents
│   ├── reindex_v7_to_v8.py  # Copies an index to a new generation without
│   │                        #   re-embedding, and reports success only for a
│   │                        #   copy it has polled to completion and counted
│   ├── check_commit_attribution.py  # The commit-msg hook: refuses a message that
│   │                                #   credits an AI tool
│   └── tolerance.py       # The one --allow-… rule the three gating scripts
│                          #   share: a fraction is floored, never rounded
├── builds/                # Per-build manifests, reports and verification notes
├── tests/
│   ├── conftest.py        # Puts src/ on sys.path so tests import normally
│   ├── test_brand_split.py             # One brand value per brand; legal form kept whole
│   ├── test_business_signal_values.py  # margin / popularity derivation
│   ├── test_canonical_parents.py       # Canonical parent map and its tie-break
│   ├── test_category_addressing.py     # One primary address per category, prefix-closed union
│   ├── test_category_path_gate.py      # End-to-end tests for the category_path gate
│   ├── test_commit_attribution_hook.py  # A commit crediting an AI tool is refused
│   ├── test_index_verification.py      # Index-vs-manifest checks, on captured ES envelopes
│   ├── test_multi_address.py           # The DAG shapes: divergence, diamond, nested
│   │                                   #   diamond, and the second leaf a product holds
│   ├── test_primary_stability.py       # No product's primary breadcrumb moved when the
│   │                                   #   alternate addresses were restored
│   ├── test_taxonomy.py   # Regression tests for the hierarchy builder
│   └── fixtures/          # Real OFF products + pruned taxonomy, checked in
├── pyproject.toml         # Dependencies
└── README.md
```

### Running the tests

The tests need no network and no data dump — they build a synthetic taxonomy and
a two-record input on the fly, and pass `--allow-unpinned-taxonomy` because a
fixture taxonomy is by construction not the pinned snapshot:

```bash
uv run --with pytest python -m pytest tests/ -v
```

Each test file is also runnable on its own (`python tests/test_taxonomy.py`).
CI runs the same suite on every push and pull request.

### Commit hooks

Install the hooks once per clone, with [pre-commit](https://pre-commit.com):

```bash
pre-commit install
```

A commit whose message credits an AI tool, such as an AI co-author trailer, is
then refused, and the message names the line to remove. CI does not check this,
so a clone without the hooks is not covered. Any `Assisted-by:` trailer and any
`[bot]` co-author is refused too. To run the tests before each push as well, add
`pre-commit install --hook-type pre-push`.

## Quickstart (uv)

Both commands below take the default taxonomy path, so they need the pinned
snapshot at `data/json_source/categories.json` and stop with a named error if it
is not there — add `--fetch-taxonomy` on a first run to download it (see [The
snapshot is
pinned](#the-snapshot-is-pinned-and-a-run-that-cannot-get-it-stops)).

Create and run a small sample (recommended first step):

```bash
uv run -m off_demo_extract.extract \
  --lang en \
  --require-category \
  --output data/products/sample_2k_front_en.ndjson \
  --report data/products/sample_2k_front_en_report.json \
  --max-output-records 2000 \
  --max-input-lines 3000000
```

The script will prompt for confirmation if the output file already exists. To bypass this, add the `--yes` flag.

Run full extraction (no arbitrary cutoff; reads to EOF):

```bash
uv run -m off_demo_extract.extract \
  --lang en \
  --require-category \
  --output data/products/off_en_clean_categorized.ndjson \
  --report data/products/report_categorized.json \
  --progress-every 500000
```


## Licensing and data reuse (important)

- This repository’s code is licensed under the MIT License (see `LICENSE`).
- Open Food Facts data and images are governed by Open Food Facts’ licenses and terms.

OFF data reuse is based on ODbL (attribution + share-alike). Image URL construction follows OFF documentation.

See `DATA_LICENSE.md` for links to the authoritative Open Food Facts pages and a short summary.
