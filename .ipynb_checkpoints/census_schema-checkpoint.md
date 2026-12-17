# Census schema — census.canada and census.usa

Both Kafka topics use the same 15 columns, in this order. Every message also carries
`schema_version` (1) and `source_file` (the CSV name). The data is **synthetic practice
data**: names and code formats are real, every number was generated. Never quote these
numbers as facts about Canada or the USA.

Canada rows come from census divisions (Statistics Canada, Census Profile 2021).
USA rows come from counties (U.S. Census Bureau, ACS 2017–2021 5-year estimates).
The two sources do not measure everything the same way; the differences are noted below.

## country
Text, `Canada` or `USA`. Tells which topic the row came from (`census.canada` or `census.usa`).

## region
Text. The province or territory (Canada) or the state, including the District of Columbia (USA).
Used by `query_census(group_by="region")`.

## area_code
Text. Canada: the 4-digit census division code (2 digits province + 2 digits division).
USA: the 5-digit county FIPS code (2 digits state + 3 digits county). Always read it as
text so leading zeros stay (`01001`, not `1001`). It is also the Kafka message key.

## area_name
Text. Name of the census division or county. In these practice files every area is
named `Synthetic area <code>`.

## population
Integer, persons. Total population of the area. Canada counts the usual residents on
census day (May 11, 2021); the ACS gives an average estimate over 2017–2021.

## land_area_km2
Number, square kilometres. Land area only, without water. The Census Bureau publishes
square miles; they are converted to km² (1 mi² = 2.58999 km²).

## pop_density
Number, people per km². population ÷ land_area_km2. Very skewed: a few urban areas
are hundreds of times denser than rural ones, so use a median or a log scale.

## median_age
Number, years. Half the population is younger, half older. Measured the same way in
both countries.

## pct_age_65_plus
Number, percent (0–100). Share of the total population aged 65 and over. Comparable
between the two countries.

## median_household_income
Number, local currency: CAD for Canada, USD for the USA. Half the households earn less.
Not comparable across countries as is. Canada: median total income of households,
before tax, for the year 2020 (the census asks about the previous year, a year with
pandemic benefits). USA: median household income in the past 12 months, in 2021
inflation-adjusted dollars, averaged over 2017–2021.

## median_household_income_usd
Number, US dollars. The same income converted to USD so the two countries can be put
on one axis. USA rows: unchanged. Canada rows: CAD ÷ 1.3415 CAD per USD, the Bank of
Canada annual average for 2020, the year the 2021 census asks about. One yearly rate ignores daily movements and the
difference in prices between the countries (purchasing power), so it is an approximation.
Use this column, not `median_household_income`, when `topic="both"`.

## pct_bachelor_or_higher
Number, percent (0–100). Share of adults with a bachelor's degree or higher.
Different age bases: Statistics Canada usually reports the population aged 25 to 64,
the ACS reports the population aged 25 and over (including retirees, who studied less).
This tends to make US areas with many seniors look less educated than a same-age comparison would.

## unemployment_rate
Number, percent (0–100) of the labour force that is unemployed. Canada: people aged 15+
during the census reference week in May 2021 (still affected by COVID-19). USA: civilian
labour force aged 16+, averaged over 2017–2021. A few cells are empty in the practice
files; tools drop those rows and report how many.

## avg_household_size
Number, persons per household. Population in private households ÷ number of households.
Comparable between the two countries.

## pct_foreign_born
Number, percent (0–100). Share of people born outside the country. Canada counts
immigrants (and, depending on the table, non-permanent residents); the USA counts
everyone who was not a US citizen at birth. Close but not identical definitions.

## Which tool for which question
- compare, average, top, which region → `query_census`
- predict, explain, relationship, depends on, effect of → `run_linear_regression`
- group, cluster, segment, similar, types of regions → `run_kmeans`
- a question about what a column means → no tool, answer from this file
