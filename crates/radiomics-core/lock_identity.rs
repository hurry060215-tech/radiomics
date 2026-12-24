//! Stable dependency identities across workspace and pruned Python distributions.
//!
//! Cargo disambiguates a dependency with a version or source only when another
//! package shares its name. Resolve the edges before hashing so that dropping a
//! CLI-only package cannot change the identity of the core dependency graph.

use serde::Deserialize;
use std::collections::BTreeSet;

#[derive(Deserialize)]
struct Lock {
    package: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    version: String,
    source: Option<String>,
    checksum: Option<String>,
    #[serde(default)]
    dependencies: Vec<String>,
}

type Identity<'a> = (&'a str, &'a str, Option<&'a str>, Option<&'a str>);

impl Package {
    fn identity(&self) -> Identity<'_> {
        (
            &self.name,
            &self.version,
            self.source.as_deref(),
            self.checksum.as_deref(),
        )
    }

    fn matches(&self, key: &str) -> bool {
        let mut words = key.splitn(3, ' ');
        if words.next() != Some(self.name.as_str()) {
            return false;
        }
        if words.next().is_some_and(|version| version != self.version) {
            return false;
        }
        words.next().is_none_or(|src| {
            let expected = src.trim_start_matches('(').trim_end_matches(')');
            self.source.as_deref().is_some_and(|s| {
                s == expected || s.split_once('#').is_some_and(|(base, _)| base == expected)
            })
        })
    }
}

fn resolve<'a>(packages: &'a [Package], key: &str) -> Result<&'a Package, String> {
    let mut matched = packages.iter().filter(|p| p.matches(key));
    let item = matched
        .next()
        .ok_or_else(|| format!("Missing locked dependency {key}"))?;
    if matched.next().is_some() {
        return Err(format!("Ambiguous locked dependency {key}"));
    }
    Ok(item)
}

pub fn canonical_graph(text: &str, name: &str, version: &str) -> Result<Vec<u8>, String> {
    let lock: Lock = toml::from_str(text).map_err(|error| error.to_string())?;
    let core = resolve(&lock.package, &format!("{name} {version}"))?;
    let mut todo = vec![core];
    let mut visited = BTreeSet::new();
    let mut graph = Vec::new();
    while let Some(parent) = todo.pop() {
        let id = parent.identity();
        if !visited.insert(id) {
            continue;
        }
        let mut children = Vec::new();
        for key in &parent.dependencies {
            let child = resolve(&lock.package, key)?;
            children.push(child.identity());
            todo.push(child);
        }
        children.sort_unstable();
        graph.push((id, children));
    }
    graph.sort_unstable();
    serde_json::to_vec(&graph).map_err(|error| error.to_string())
}
