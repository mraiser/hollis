use ndata::dataobject::DataObject;
use crate::hollis::audio::cortex::cortex;
pub fn execute(o: DataObject) -> DataObject {
    ::flowlang::rustcmd::guard(&o, &[], || {
        init()
    })
}

pub fn init() -> DataObject {
cortex()

}
