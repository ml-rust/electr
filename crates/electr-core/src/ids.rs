//! Strongly typed entity identifiers for power network components.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Unique identifier for a network bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BusId(
    /// Numeric bus identifier.
    pub u32,
);

impl BusId {
    /// Creates a new bus identifier from a raw `u32` value.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

impl From<u32> for BusId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<BusId> for u32 {
    fn from(id: BusId) -> Self {
        id.0
    }
}

impl fmt::Display for BusId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique identifier for a network branch (line, cable, or transformer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BranchId(
    /// Numeric branch identifier.
    pub u32,
);

impl BranchId {
    /// Creates a new branch identifier from a raw `u32` value.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

impl From<u32> for BranchId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<BranchId> for u32 {
    fn from(id: BranchId) -> Self {
        id.0
    }
}

impl fmt::Display for BranchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique identifier for a synchronous or inverter-based generator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GeneratorId(
    /// Numeric generator identifier.
    pub u32,
);

impl GeneratorId {
    /// Creates a new generator identifier from a raw `u32` value.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

impl From<u32> for GeneratorId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<GeneratorId> for u32 {
    fn from(id: GeneratorId) -> Self {
        id.0
    }
}

impl fmt::Display for GeneratorId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique identifier for a bus load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LoadId(
    /// Numeric load identifier.
    pub u32,
);

impl LoadId {
    /// Creates a new load identifier from a raw `u32` value.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }
}

impl From<u32> for LoadId {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

impl From<LoadId> for u32 {
    fn from(id: LoadId) -> Self {
        id.0
    }
}

impl fmt::Display for LoadId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{BranchId, BusId, GeneratorId, LoadId};

    #[test]
    fn ids_order_display_and_json_roundtrip() -> Result<(), serde_json::Error> {
        let b1 = BusId(1);
        let b2 = BusId::new(2);
        let b3 = BusId::from(3_u32);
        assert!(b1 < b2);
        assert!(b2 < b3);
        assert_eq!(u32::from(b2), 2);
        assert_eq!(b1.to_string(), "1");
        assert_eq!(BranchId(4).to_string(), "4");
        assert_eq!(GeneratorId(5).to_string(), "5");
        assert_eq!(LoadId(6).to_string(), "6");

        let mut map = BTreeMap::new();
        map.insert(b2, "bus-two");
        map.insert(b1, "bus-one");
        let json = serde_json::to_string(&map)?;
        let decoded: BTreeMap<BusId, String> = serde_json::from_str(&json)?;
        assert_eq!(decoded.get(&b1).map(String::as_str), Some("bus-one"));
        assert_eq!(decoded.get(&b2).map(String::as_str), Some("bus-two"));
        Ok(())
    }
}
