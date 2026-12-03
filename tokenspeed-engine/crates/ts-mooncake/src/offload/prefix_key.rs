// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Immutable query-local names and compact object indices.
use std::{
    collections::HashMap,
    ops::Deref,
    sync::{Arc, OnceLock},
};
pub(super) struct KeyParts {
    pub(super) names: [u32; 3],
    rendered: OnceLock<String>,
}
pub(super) struct KeySpace {
    pub(super) dictionaries: [Vec<Arc<str>>; 3],
    pub(super) objects: Vec<KeyParts>,
}
impl KeySpace {
    fn components(&self, index: usize) -> (&str, &str, &str) {
        let [p, h, s] = self.objects[index].names;
        (
            &self.dictionaries[0][p as usize],
            &self.dictionaries[1][h as usize],
            &self.dictionaries[2][s as usize],
        )
    }
}
impl std::fmt::Debug for KeySpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeySpace")
            .field("object_count", &self.objects.len())
            .finish()
    }
}
#[derive(Debug, Clone)]
enum Identity {
    Literal(String),
    Shared { table: Arc<KeySpace>, index: usize },
}
/// A stored name or an index into immutable query-local dictionaries.
#[derive(Debug, Clone)]
pub struct PrefixKey(Identity);
pub(super) fn valid_component(value: &str, kind: usize) -> bool {
    !value.is_empty()
        && value.len() <= 4096
        && !value.contains('\0')
        && if kind == 2 {
            value.starts_with('|')
        } else {
            !value.contains(['_', '|'])
        }
}
impl PrefixKey {
    /// Share dictionaries and object references in their immutable query order.
    pub fn indexed(
        prefixes: Vec<Arc<str>>,
        hashes: Vec<Arc<str>>,
        suffixes: Vec<Arc<str>>,
        objects: Vec<(u32, u32, u32)>,
    ) -> Result<impl ExactSizeIterator<Item = Self> + DoubleEndedIterator, super::Error> {
        let dictionaries = [prefixes, hashes, suffixes];
        if objects.iter().any(|&(p, h, s)| {
            [p, h, s]
                .iter()
                .zip(&dictionaries)
                .any(|(&i, d)| i as usize >= d.len())
        }) {
            return Err(super::Error(
                "key component index outside dictionary".into(),
            ));
        }
        let table = Arc::new(KeySpace {
            dictionaries,
            objects: objects
                .into_iter()
                .map(|(p, h, s)| KeyParts {
                    names: [p, h, s],
                    rendered: OnceLock::new(),
                })
                .collect(),
        });
        Ok((0..table.objects.len()).map(move |index| {
            Self(Identity::Shared {
                table: table.clone(),
                index,
            })
        }))
    }
    /// Intern a batch of component names without changing stored identities.
    pub fn shared(components: Vec<(Arc<str>, Arc<str>, Arc<str>)>) -> Vec<Self> {
        let mut maps: [HashMap<Arc<str>, u32>; 3] = Default::default();
        let mut dictionaries: [Vec<Arc<str>>; 3] = Default::default();
        let objects = components
            .into_iter()
            .map(|(p, h, s)| {
                let mut refs = [0; 3];
                for (kind, value) in [p, h, s].into_iter().enumerate() {
                    let next = dictionaries[kind].len() as u32;
                    refs[kind] = *maps[kind].entry(value.clone()).or_insert_with(|| {
                        dictionaries[kind].push(value);
                        next
                    });
                }
                (refs[0], refs[1], refs[2])
            })
            .collect();
        let [prefixes, hashes, suffixes] = dictionaries;
        Self::indexed(prefixes, hashes, suffixes, objects)
            .expect("interned key component indices")
            .collect()
    }
    /// Construct one component key without changing its stored name.
    pub fn parts(prefix: Arc<str>, hash: Arc<str>, suffix: Arc<str>) -> Self {
        Self::shared(vec![(prefix, hash, suffix)])
            .pop()
            .expect("one component key")
    }
    pub(super) fn table(&self) -> Option<(&KeySpace, usize)> {
        match &self.0 {
            Identity::Shared { table, index } => Some((table, *index)),
            _ => None,
        }
    }
    /// Borrow compact components without rendering a stored name.
    pub fn components(&self) -> Option<(&str, &str, &str)> {
        self.table().map(|(t, i)| t.components(i))
    }
    /// Render the exact stored name once, on demand.
    pub fn as_str(&self) -> &str {
        match &self.0 {
            Identity::Literal(key) => key,
            Identity::Shared { table, index } => table.objects[*index].rendered.get_or_init(|| {
                let (p, h, s) = table.components(*index);
                let mut key = String::with_capacity(p.len() + h.len() + s.len() + 1);
                key.push_str(p);
                key.push('_');
                key.push_str(h);
                key.push_str(s);
                key
            }),
        }
    }
    /// Check component delimiters and expanded size without rendering a key.
    pub fn valid(&self) -> bool {
        match self.components() {
            None => {
                !self.as_str().is_empty()
                    && self.as_str().len() <= 4096
                    && !self.as_str().contains('\0')
            }
            Some((p, h, s)) => {
                valid_component(p, 0)
                    && valid_component(h, 1)
                    && valid_component(s, 2)
                    && p.len() + h.len() + s.len() + 1 <= 4096
            }
        }
    }
}
impl From<String> for PrefixKey {
    fn from(key: String) -> Self {
        Self(Identity::Literal(key))
    }
}
impl From<&str> for PrefixKey {
    fn from(key: &str) -> Self {
        Self::from(key.to_owned())
    }
}
impl Deref for PrefixKey {
    type Target = str;
    fn deref(&self) -> &str {
        self.as_str()
    }
}
impl PartialEq for PrefixKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}
impl Eq for PrefixKey {}
impl std::hash::Hash for PrefixKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(self.as_str(), state)
    }
}
impl std::borrow::Borrow<str> for PrefixKey {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}
impl std::fmt::Display for PrefixKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}
impl serde::Serialize for PrefixKey {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn component_validation_and_literal_encoding_preserve_keys() {
        let mut keys = PrefixKey::shared(vec![
            (
                "tsl3-example".into(),
                "abcdef".into(),
                "|g2|o3|r7|c0".into(),
            ),
            (
                "tsl3-example".into(),
                "defabc".into(),
                "|g2|o3|r7|c0".into(),
            ),
        ]);
        let key = keys.remove(0);
        assert!(key.valid());
        let (table, index) = key.table().unwrap();
        assert!(table.objects[index].rendered.get().is_none());
        assert_eq!(
            serde_json::to_string(&key).unwrap(),
            "\"tsl3-example_abcdef|g2|o3|r7|c0\""
        );
        assert_eq!(key.clone().as_str(), key.as_str());
        assert_eq!(keys[0].as_str(), "tsl3-example_defabc|g2|o3|r7|c0");
        drop(keys);
        assert_eq!(key.as_str(), "tsl3-example_abcdef|g2|o3|r7|c0");
        for (p, h, s) in [
            ("x_y", "h", "|r0"),
            ("x", "h|g0", "|r0"),
            ("x", "h", "r0"),
            ("x", "h", "|\0"),
        ] {
            assert!(!PrefixKey::parts(p.into(), h.into(), s.into()).valid());
        }
        assert!(PrefixKey::indexed(
            vec!["p".into()],
            vec!["h".into()],
            vec!["|s".into()],
            vec![(1, 0, 0)]
        )
        .is_err());
    }
}
