/*
Copyright 2025.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package support

import (
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/onsi/gomega"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	fakecore "k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/rest"
	k8stesting "k8s.io/client-go/testing"
)

func TestPollPodLogsForStatusRetriesLogErrors(t *testing.T) {
	for _, status := range []string{"SUCCESS", "FAILURE"} {
		t.Run(status, func(t *testing.T) {
			var requests atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if requests.Add(1) == 1 {
					http.Error(w, "temporary log error", http.StatusInternalServerError)
					return
				}
				_, _ = io.WriteString(w, "NOTEBOOK_STATUS: "+status)
			}))
			defer server.Close()

			test := WithConfig(t, &rest.Config{Host: server.URL})
			err := PollPodLogsForStatus(test, "test-namespace", "test-pod", "notebook", 5*time.Second)
			if status == "FAILURE" {
				test.Expect(err).To(gomega.MatchError("pod execution failed"))
			} else {
				test.Expect(err).NotTo(gomega.HaveOccurred())
			}
			test.Expect(requests.Load()).To(gomega.BeNumerically(">=", 2))
		})
	}
}

func TestCreatePod(t *testing.T) {
	test := NewTest(t)
	var requested *corev1.Pod
	coreClient := test.client.Core().(*fakecore.Clientset)
	coreClient.PrependReactor("create", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		requested = action.(k8stesting.CreateAction).GetObject().(*corev1.Pod)
		created := requested.DeepCopy()
		created.Name = "probe-abc123"
		return true, created, nil
	})

	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{GenerateName: "probe-", Labels: map[string]string{"purpose": "test"}},
		Spec:       corev1.PodSpec{RestartPolicy: corev1.RestartPolicyNever},
	}
	created := CreatePod(test, "arbitrary-namespace", pod)

	test.Expect(requested).NotTo(gomega.BeNil())
	test.Expect(requested.Name).To(gomega.BeEmpty())
	test.Expect(requested.GenerateName).To(gomega.Equal("probe-"))
	test.Expect(requested.Namespace).To(gomega.Equal("arbitrary-namespace"))
	test.Expect(requested.Spec.RestartPolicy).To(gomega.Equal(corev1.RestartPolicyNever))
	test.Expect(created.Name).To(gomega.Equal("probe-abc123"))
	test.Expect(created.Namespace).To(gomega.Equal("arbitrary-namespace"))
	test.Expect(pod.Namespace).To(gomega.BeEmpty(), "CreatePod should not mutate the caller's pod")
}

func TestGetPods(t *testing.T) {
	test := NewTest(t)

	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "test-pod",
			Namespace: "test-namespace",
		},
	}

	test.client.Core().CoreV1().Pods("test-namespace").Create(test.ctx, pod, metav1.CreateOptions{})

	// Call the GetPods function with the fake client and namespace
	pods := GetPods(test, "test-namespace", metav1.ListOptions{})

	test.Expect(pods).Should(gomega.HaveLen(1), "Expected 1 pod, but got %d", len(pods))
	test.Expect(pods[0].Name).To(gomega.Equal("test-pod"), "Expected pod name 'test-pod', but got '%s'", pods[0].Name)
}

func TestGetNodes(t *testing.T) {
	test := NewTest(t)
	node := &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{
			Name: "test-node",
		},
	}

	test.client.Core().CoreV1().Nodes().Create(test.ctx, node, metav1.CreateOptions{})
	nodes := GetNodes(test)

	test.Expect(nodes).Should(gomega.HaveLen(1), "Expected 1 node, but got %d", len(nodes))
	test.Expect(nodes[0].Name).To(gomega.Equal("test-node"), "Expected node name 'test-node', but got '%s'", nodes[0].Name)

}

func TestResourceName(t *testing.T) {
	type TestStruct struct {
		Name string
	}
	test := NewTest(t)

	obj := TestStruct{Name: "test-resource"}
	resourceName, err := ResourceName(obj)

	test.Expect(err).To(gomega.BeNil(), "Expected no error, but got '%v'", err)
	test.Expect(resourceName).To(gomega.Equal("test-resource"), "Expected resource name 'test-resource', but got '%s'", resourceName)
}

func TestGetServiceAccount(t *testing.T) {
	test := NewTest(t)

	createdSa := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "my-sa",
			Namespace: "my-namespace",
		},
	}

	test.client.Core().CoreV1().ServiceAccounts("my-namespace").Create(test.ctx, createdSa, metav1.CreateOptions{})
	sa := GetServiceAccount(test, "my-namespace", "my-sa")

	test.Expect(sa.Name).To(gomega.Equal("my-sa"))
	test.Expect(sa.Namespace).To(gomega.Equal("my-namespace"))
}

func TestGetServiceAccounts(t *testing.T) {
	test := NewTest(t)

	createdSa := &corev1.ServiceAccount{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "my-sa-1",
			Namespace: "my-namespace",
		},
	}

	test.client.Core().CoreV1().ServiceAccounts("my-namespace").Create(test.ctx, createdSa, metav1.CreateOptions{})
	sas := GetServiceAccounts(test, "my-namespace")

	test.Expect(len(sas)).To(gomega.Equal(1))
	test.Expect(sas[0].Name).To(gomega.Equal("my-sa-1"))
	test.Expect(sas[0].Namespace).To(gomega.Equal("my-namespace"))
}
