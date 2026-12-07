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

//! Batched location and segment lifecycle protocol; payloads stay in 3FS.
use crate::{hf3fs_usrbio::Location, StoreError};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::Duration,
};

pub(crate) struct MetadataClient {
    agent: ureq::Agent,
    url: String,
    storage_id: String,
    epoch: String,
}
#[derive(Deserialize)]
struct Reply {
    count: u64,
    id: u32,
}
fn failed(error: impl std::fmt::Display) -> StoreError {
    StoreError(format!("3FS metadata: {error}"))
}
// Directory-wide identities, not per-object files. Never overwrite a live identity.
fn marker(root: &Path, name: &str, value: &str) -> Result<String, StoreError> {
    let path = root.join(name);
    if !path.exists() {
        let temporary = root.join(format!(".{name}-{}", std::process::id()));
        let result = (|| {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            f.write_all(value.as_bytes())?;
            f.sync_all()?;
            match fs::hard_link(&temporary, &path) {
                Ok(()) => fs::File::open(root)?.sync_all(),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(e) => Err(e),
            }
        })();
        // Only unlink a temporary created by this call, including after publication.
        if result.is_ok() {
            fs::remove_file(&temporary).map_err(failed)?;
        }
        result.map_err(failed)?;
    }
    fs::read_to_string(path).map_err(failed)
}
impl MetadataClient {
    pub(crate) fn epoch(&self) -> &str {
        &self.epoch
    }
    pub(crate) fn connect(url: &str, timeout_ms: u64, root: &Path) -> Result<Self, StoreError> {
        let uri: ureq::http::Uri = url.parse().map_err(failed)?;
        if uri.scheme_str() != Some("http")
            || uri.authority().is_none()
            || uri.authority().is_some_and(|a| a.as_str().contains('@'))
            || uri.path() != "/"
            || uri.query().is_some()
        {
            return Err(failed("expected an HTTP origin"));
        }
        let proposed = fs::read_to_string("/proc/sys/kernel/random/uuid")
            .map_err(failed)?
            .trim()
            .replace('-', "");
        let storage_id = marker(root, ".store-id", &proposed)?;
        if storage_id.len() != 32 || !storage_id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(failed("invalid storage identity"));
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_millis(timeout_ms)))
            .proxy(None)
            .max_redirects(0)
            .build()
            .into();
        #[derive(Deserialize)]
        struct Session {
            epoch: String,
        }
        let session: Session = agent
            .get(format!("{}/v3/session", url.trim_end_matches('/')))
            .call()
            .map_err(failed)?
            .body_mut()
            .read_json()
            .map_err(failed)?;
        if session.epoch.len() != 32 || !session.epoch.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(failed("invalid catalog epoch"));
        }
        if marker(root, ".catalog-epoch", &session.epoch)? != session.epoch {
            return Err(failed("Master restarted without metadata recovery; reconcile old files/quota before reuse"));
        }
        let client = Self {
            agent,
            url: url.trim_end_matches('/').to_owned(),
            storage_id,
            epoch: session.epoch,
        };
        client.lookup(&[])?;
        Ok(client)
    }
    fn post<T: DeserializeOwned>(
        &self,
        operation: &str,
        mut body: serde_json::Value,
    ) -> Result<T, StoreError> {
        body["epoch"] = json!(self.epoch);
        body["storage_id"] = json!(self.storage_id);
        self.agent
            .post(format!("{}/v3/{operation}", self.url))
            .send_json(body)
            .map_err(failed)?
            .body_mut()
            .read_json()
            .map_err(failed)
    }
    pub(crate) fn lookup(&self, keys: &[String]) -> Result<Vec<Option<Location>>, StoreError> {
        let mut groups: BTreeMap<&str, Vec<(usize, [u8; 32])>> = BTreeMap::new();
        if keys.is_empty() {
            groups.insert("", Vec::new());
        }
        for (position, key) in keys.iter().enumerate() {
            let (prefix, _) = key
                .split_once('_')
                .ok_or_else(|| failed("invalid namespace"))?;
            groups
                .entry(prefix)
                .or_default()
                .push((position, Sha256::digest(key.as_bytes()).into()));
        }
        let mut locations = vec![None; keys.len()];
        for (prefix, group) in groups {
            let mut body = b"3FR3".to_vec();
            body.extend(self.epoch.as_bytes());
            body.extend(self.storage_id.as_bytes());
            body.extend((prefix.len() as u32).to_le_bytes());
            body.extend(prefix.as_bytes());
            body.extend((group.len() as u32).to_le_bytes());
            for (_, key) in &group {
                body.extend(key);
            }
            let bytes = self
                .agent
                .post(format!("{}/v3/resolve", self.url))
                .send(body.as_slice())
                .map_err(failed)?
                .body_mut()
                .read_to_vec()
                .map_err(failed)?;
            if bytes.len() < 8
                || &bytes[..4] != b"3FL3"
                || u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes")) as usize
                    != group.len()
            {
                return Err(failed("invalid binary lookup response"));
            }
            let mut remaining = &bytes[8..];
            for (position, _) in group {
                let Some((&present, tail)) = remaining.split_first() else {
                    return Err(failed("truncated lookup"));
                };
                remaining = tail;
                match present {
                    0 => {}
                    1 => {
                        if remaining.len() < 44 {
                            return Err(failed("truncated location"));
                        }
                        let location = Location {
                            segment_id: u32::from_le_bytes(remaining[..4].try_into().expect("id")),
                            segment: std::str::from_utf8(&remaining[4..36])
                                .map_err(failed)?
                                .to_owned(),
                            offset: u32::from_le_bytes(
                                remaining[36..40].try_into().expect("offset"),
                            ) as usize,
                            size: u32::from_le_bytes(remaining[40..44].try_into().expect("length"))
                                as usize,
                        };
                        if !location.valid() {
                            return Err(failed("invalid location"));
                        }
                        locations[position] = Some(location);
                        remaining = &remaining[44..];
                    }
                    _ => return Err(failed("invalid presence marker")),
                }
            }
            if !remaining.is_empty() {
                return Err(failed("trailing lookup data"));
            }
        }
        Ok(locations)
    }
    pub(crate) fn register(
        &self,
        prefix: &str,
        uuid: &str,
        kind: &str,
        capacity: usize,
    ) -> Result<u32, StoreError> {
        let reply: Reply = self.post(
            "register",
            json!({"prefix":prefix,"uuid":uuid,"kind":kind,"capacity":capacity}),
        )?;
        if reply.id == 0 {
            return Err(failed("invalid segment id"));
        }
        Ok(reply.id)
    }
    pub(crate) fn seal(
        &self,
        id: u32,
        bytes: usize,
        manifest_offset: usize,
        manifest_bytes: usize,
    ) -> Result<(), StoreError> {
        let _:Reply=self.post("seal",json!({"id":id,"bytes":bytes,"manifest_offset":manifest_offset,"manifest_bytes":manifest_bytes}))?;
        Ok(())
    }
    pub(crate) fn publish(
        &self,
        records: &[(String, Location)],
        id: u32,
        frame_offset: usize,
        frame_bytes: usize,
    ) -> Result<(), StoreError> {
        let reply:Reply=self.post("publish",json!({"records":records,"id":id,"manifest_offset":frame_offset,"manifest_bytes":frame_bytes}))?;
        if reply.count != records.len() as u64 {
            return Err(failed("incomplete publication"));
        }
        Ok(())
    }
    pub(crate) fn touch(&self, ids: &[u32]) -> Result<(), StoreError> {
        if ids.is_empty() {
            return Ok(());
        }
        let _: Reply = self.post("touch", json!({"ids":ids}))?;
        Ok(())
    }
    pub(crate) fn heartbeat(&self, ids: &[u32]) -> Result<Vec<u32>, StoreError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        #[derive(Deserialize)]
        struct Status {
            retired: Vec<u32>,
        }
        let status: Status = self.post("heartbeat", json!({"ids": ids}))?;
        Ok(status.retired)
    }
    pub(crate) fn clear(&self, prefix: &str) -> Result<(), StoreError> {
        let prefix = prefix
            .strip_suffix('_')
            .ok_or_else(|| failed("clear requires complete namespace prefix"))?;
        let _: Reply = self.post("clear", json!({"prefix":prefix}))?;
        Ok(())
    }
}
