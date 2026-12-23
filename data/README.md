# Data and attribution

Source: Vito, S. (2008). *Air Quality* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C59K5F](https://doi.org/10.24432/C59K5F).

- [Official dataset documentation](https://archive.ics.uci.edu/dataset/360/air+quality)
- [Official download ZIP](https://archive.ics.uci.edu/static/public/360/air+quality.zip)
- Dataset creator: Saverio Vito
- Data license: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- The included AirQualityUCI.csv is the original CSV extracted unchanged from the official ZIP. SHA-256: `13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996`.

The scripts parse the CSV's semicolon delimiter, decimal commas, day/month/year dates and dot-separated times. They convert the documented -200 missing sentinel to NaN, exclude non-timestamped rows, sort the records and subset labeled observations as described in the main README. The derived results and charts contain modified/aggregated measurements from this dataset.

The source's descriptive page references 9,358 instances; the included file yields 9,357 valid timestamped rows after parsing. The actual file is the analysis input.
