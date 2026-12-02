use chrono::DateTime;
use serde_json::Value;

/// Renders a JSON value as a table cell: strings bare, `null` empty, everything else as JSON.
pub fn cell(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

pub fn usd(value: &Value) -> String {
    let Some(amount) = value.as_f64() else {
        return String::new();
    };
    let cents = format!("{:.2}", amount.abs());
    let (whole, fraction) = cents.split_once('.').unwrap_or((&cents, "00"));
    let mut grouped = String::new();
    for (index, digit) in whole.chars().enumerate() {
        if index > 0 && (whole.len() - index) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    let sign = if amount < 0.0 { "-" } else { "" };
    format!("{sign}${grouped}.{fraction}")
}

pub fn time(value: &Value) -> String {
    #[allow(clippy::cast_possible_truncation)]
    let seconds = value.as_f64().map(|seconds| seconds as i64);
    seconds
        .and_then(|seconds| DateTime::from_timestamp(seconds, 0))
        .map(|at| at.format("%Y-%m-%d %H:%M").to_string())
        .unwrap_or_default()
}

pub fn size(value: &Value) -> String {
    let Some(mut amount) = value.as_f64() else {
        return "-".to_owned();
    };
    if amount < 1000.0 {
        return format!("{amount:.0} B");
    }
    for unit in ["KB", "MB"] {
        amount /= 1000.0;
        if amount < 1000.0 {
            return format!("{amount:.1} {unit}");
        }
    }
    format!("{:.1} GB", amount / 1000.0)
}

/// Left-aligned columns separated by two spaces, the way `ls` and `kubectl` print.
pub fn table(headers: &[&str], rows: &[Vec<String>]) -> String {
    let mut widths: Vec<usize> = headers
        .iter()
        .map(|header| header.chars().count())
        .collect();
    for row in rows {
        for (width, value) in widths.iter_mut().zip(row) {
            *width = (*width).max(value.chars().count());
        }
    }
    let line = |values: Vec<&str>| {
        let padded: Vec<String> = values
            .iter()
            .zip(&widths)
            .map(|(value, width)| format!("{value:<width$}"))
            .collect();
        padded.join("  ").trim_end().to_owned()
    };
    let mut lines = vec![line(headers.to_vec())];
    lines.extend(
        rows.iter()
            .map(|row| line(row.iter().map(String::as_str).collect())),
    );
    lines.join("\n")
}

/// `key  value` lines for the non-null fields of a JSON object, skipping `hidden` keys.
pub fn details(object: &Value, hidden: &[&str]) -> String {
    let Some(fields) = object.as_object() else {
        return cell(object);
    };
    let shown: Vec<(&String, &Value)> = fields
        .iter()
        .filter(|(key, _)| !hidden.contains(&key.as_str()))
        .collect();
    let width = shown.iter().map(|(key, _)| key.len()).max().unwrap_or(0);
    shown
        .iter()
        .filter(|(_, value)| !value.is_null())
        .map(|(key, value)| format!("{key:<width$}  {}", cell(value)))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn formats_money_sizes_and_times() {
        assert_eq!(usd(&json!(1_234_567.891)), "$1,234,567.89");
        assert_eq!(usd(&json!(0.004)), "$0.00");
        assert_eq!(usd(&Value::Null), "");
        assert_eq!(size(&json!(512)), "512 B");
        assert_eq!(size(&json!(38_500_000)), "38.5 MB");
        assert_eq!(size(&json!(2_500_000_000_u64)), "2.5 GB");
        assert_eq!(size(&Value::Null), "-");
        assert_eq!(time(&json!(1_796_154_720.5)), "2026-12-01 19:52");
    }
}
