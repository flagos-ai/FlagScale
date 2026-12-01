# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest

from flagscale.runner.utils import parse_hostfile


@pytest.fixture
def mock_os_path_isfile(mocker):
    return mocker.patch("os.path.isfile", return_value=True)


@pytest.fixture
def mock_open(mocker):
    return mocker.patch("builtins.open", mocker.mock_open())


def test_parse_hostfile_non_existing_file(mocker):
    mocker.patch("os.path.isfile", return_value=False)
    result = parse_hostfile("/path/to/non_existing_hostfile.txt")
    assert result is None


def test_parse_hostfile_correctly_formatted(mock_os_path_isfile, mock_open):
    hostfile_content = [
        "worker0 slots=16 type=A100",
        "worker1 slots=8 type=V100",
        "worker2 slots=32",
        "# comment line",
        "worker3 slots=16 type=A100",
        "# comment line",
    ]
    # expected_result = {
    #     "worker0": {"slots": 16, "type": "A100"},
    #     "worker1": {"slots": 8, "type": "V100"},
    #     "worker2": {"slots": 32, "type": None},
    #     "worker3": {"slots": 16, "type": "A100"},
    # }

    with pytest.raises(
        AssertionError, match="All hosts must have the a machine type or no machine type specified."
    ):
        mock_open.return_value.readlines.return_value = hostfile_content
        parse_hostfile("/path/to/hostfile.txt")


def test_parse_hostfile_incorrectly_formatted(mock_os_path_isfile, mock_open):
    hostfile_content = ["worker0 slots=16 type=A100", "invalid line", "# comment line"]

    mock_open.return_value.readlines.return_value = hostfile_content
    with pytest.raises(ValueError):
        parse_hostfile("/path/to/hostfile.txt")


def test_parse_hostfile_empty(mock_os_path_isfile, mock_open):
    hostfile_content = ""

    mock_open.return_value.readlines.return_value = hostfile_content
    with pytest.raises(ValueError):
        parse_hostfile("/path/to/hostfile.txt")


@pytest.mark.parametrize(
    "entry",
    [
        "worker0 slots=8oops",
        "worker0 slots=8.5",
        "worker0 slots=8e2",
        "worker0 slots=8 type=",
        "worker0 slots=8 type= A100",
        "worker0 slots=8 unexpected=value",
        "worker0 slots=8 slots=16",
        "worker0 slots=8 type=A100 unexpected=value",
        "worker0 slots=8 type=A100 type=V100",
    ],
)
@pytest.mark.parametrize("prefix", ["", "worker1 slots=4\n"])
def test_parse_hostfile_rejects_partial_matches(tmp_path, entry, prefix):
    hostfile = tmp_path / "hostfile"
    hostfile.write_text(prefix + entry + "\n")

    with pytest.raises(ValueError, match="Invalid entry in hostfile") as exc:
        parse_hostfile(str(hostfile))
    assert entry in str(exc.value)


@pytest.mark.parametrize("machine_type", [None, "A100"])
@pytest.mark.parametrize("comment", ["", " # worker", "\t# slots=999 type=ignored"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_parse_hostfile_valid_entries(tmp_path, machine_type, comment, newline):
    type_field = "" if machine_type is None else f" type={machine_type}"
    hostfile = tmp_path / "hostfile"
    lines = [
        "# cluster resources",
        "",
        f"  worker1 slots=8{type_field}{comment}  ",
        f"\tworker0\tslots=16{type_field}{comment}\t",
    ]
    hostfile.write_bytes((newline.join(lines) + newline).encode())

    resources = parse_hostfile(str(hostfile))

    assert list(resources) == ["worker1", "worker0"]
    assert resources == {
        "worker1": {"slots": 8, "type": machine_type},
        "worker0": {"slots": 16, "type": machine_type},
    }


@pytest.mark.parametrize(
    "content, error, message",
    [
        ("# only comments\n\n", ValueError, "Hostfile is empty"),
        (
            "worker0 slots=8\nworker0 slots=4\n",
            ValueError,
            "multiple entries for host",
        ),
        (
            "worker0 slots=8 type=A100\nworker1 slots=4\n",
            AssertionError,
            "All hosts must have",
        ),
    ],
)
def test_parse_hostfile_existing_errors(tmp_path, content, error, message):
    hostfile = tmp_path / "hostfile"
    hostfile.write_text(content)

    with pytest.raises(error, match=message):
        parse_hostfile(str(hostfile))
